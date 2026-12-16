//! Agent state: the system prompts, tool activation, and policy an agent
//! uses while driving a turn.

use std::collections::BTreeMap;
use std::ops::DerefMut;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use anyhow::Context;
use serde::{Deserialize, Serialize};
#[cfg(test)]
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::mpsc::UnboundedSender;
use tokio::task::{AbortHandle, JoinHandle};
use tokio_util::sync::CancellationToken;

use crate::client::message::Message;
use crate::client::protocol::ToolSpec;
use crate::client::LlmClient;
use crate::constants::agent::DEFAULT_SYSTEM_PROMPT;
use crate::constants::agent::MAX_PARALLEL_TASKS;
use crate::engine::EngineBuilder;
use crate::middleware::{ExtCmd, MiddlewareHost};
use crate::policy::Policy;
use crate::project_config::{
    project_config_path, MiddlewareActivation, ToolActivation, ToolServiceActivation,
};
use crate::protocol::{Event, EventMsg, UserInputPayload};
use crate::session::store::SessionStore;
use crate::session::Session;
use crate::tools::capability::ToolCapability;
use crate::tools::registry::root_registry;
use crate::tools::tooldefs::{ToolArgs, ToolOutput};

/// Identify the source of a message waiting in an agent's mailbox.
#[derive(Clone, Debug)]
pub(crate) enum MailType {
    Steering {
        submission_id: String,
        input: UserInputPayload,
    },
    SubAgent {
        #[allow(dead_code, reason = "reserved for future use")]
        sender_agent_id: String,
    },
    SubTaskAborted {
        subtask_id: String,
    },
    SubTaskCompleted {
        subtask_id: String,
    },
}

/// Mailbox for asynchronous communication between agents and tasks.
#[derive(Debug, Default)]
struct Mailbox {
    /// Whether this `Mailbox` is accepting a new message.
    open: bool,
    /// Messages.
    messages: Vec<(MailType, Message)>,
}

#[derive(Clone, Debug, Default)]
pub(crate) enum EventSender {
    /// default (null sender).
    #[default]
    Null,
    /// mpsc channel for publishing events (mainly for connecting to outside (front-end))
    Channel(UnboundedSender<Event>),
    /// weak-pointer to other agent. this is used for inter-agent communication.
    AgentMailbox(Weak<AgentState>),
}

impl EventSender {
    /// Whether events sent here still reach anyone.
    ///
    /// The null sender reaches no one by construction; a channel stops
    /// reaching anyone once its receiver is dropped, and an agent mailbox
    /// once the parent agent is gone.
    pub(crate) fn is_live(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Channel(tx) => !tx.is_closed(),
            Self::AgentMailbox(agent) => agent.strong_count() > 0,
        }
    }

    pub fn send(&self, event: Event) -> Result<(), anyhow::Error> {
        match self {
            Self::Null => Ok(()),
            Self::Channel(tx) => tx.send(event).map_err(anyhow::Error::from),
            Self::AgentMailbox(agent) => {
                #[allow(
                    clippy::wildcard_enum_match_arm,
                    reason = "only agent messages and terminal events become inter-agent mail"
                )]
                let mail: Option<(MailType, Message)> = match event.msg {
                    EventMsg::AgentMessage { text, .. } if !text.trim().is_empty() => Some((
                        MailType::SubAgent {
                            sender_agent_id: event.sender_id.clone(),
                        },
                        Message::sub_agent(text, event.sender_id),
                    )),
                    EventMsg::TurnAborted | EventMsg::TurnComplete => {
                        Some(if event.msg == EventMsg::TurnAborted {
                            (
                                MailType::SubTaskAborted {
                                    subtask_id: event.sender_id.clone(),
                                },
                                Message::sub_agent(
                                    format!("sub-agent ({}) is aborted.", event.sender_id),
                                    &event.sender_id,
                                ),
                            )
                        } else {
                            (
                                MailType::SubTaskCompleted {
                                    subtask_id: event.sender_id.clone(),
                                },
                                Message::sub_agent(
                                    format!("sub-agent ({}) is completed.", event.sender_id),
                                    &event.sender_id,
                                ),
                            )
                        })
                    }
                    EventMsg::Error { message, .. } => Some((
                        MailType::SubAgent {
                            sender_agent_id: event.sender_id.clone(),
                        },
                        Message::sub_agent(format!("[ERROR] {message}"), event.sender_id),
                    )),
                    _ => None,
                };
                if let (Some(rc), Some((mailtype, message))) = (agent.upgrade(), mail) {
                    if rc.try_push_mail(mailtype, message).is_err() {
                        log::warn!(
                            "sub-agent attempted to push the message to the closed mailbox."
                        );
                    }
                }
                Ok(())
            }
        }
    }
}

impl From<UnboundedSender<Event>> for EventSender {
    fn from(x: UnboundedSender<Event>) -> Self {
        Self::Channel(x)
    }
}

type SubTaskJoinHandle = JoinHandle<Result<(), anyhow::Error>>;

#[derive(Debug)]
pub(crate) struct SubTask {
    abort_handle: AbortHandle,
    state: SubTaskState,
}

impl SubTask {
    pub fn display_name(&self) -> String {
        self.state.display_name()
    }
}

#[derive(Debug)]
pub(crate) enum SubTaskState {
    SubAgent { agent_state: Arc<AgentState> },
    // this enum is for accomodating more sub-task types in future.
}

impl SubTaskState {
    pub fn display_name(&self) -> String {
        match self {
            Self::SubAgent { agent_state } => {
                format!("sub-agent_{}", agent_state.agent_id)
            }
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub enum UiKind {
    #[default]
    Unknown,
    Gui,
    Cli,
}

impl std::fmt::Display for UiKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unknown => write!(f, "unknown"),
            Self::Gui => write!(f, "gui"),
            Self::Cli => write!(f, "cli"),
        }
    }
}

/// Immutable agent profile used by the turn loop.
#[derive(Debug)]
pub struct AgentState {
    /// Stable identity included in every event emitted by this agent.
    agent_id: String,
    /// LLM client
    client: LlmClient,
    /// System prompts
    system_prompts: Arc<[Message]>,
    /// Which tool modules of the shared registry this agent may see and call.
    tool_activation: ToolActivation,
    /// Which services of those modules are on.
    tool_services: ToolServiceActivation,
    /// Working directory tool calls run in (bash cwd; base for relative paths).
    cwd: PathBuf,
    /// Policy
    policy: Policy,
    /// Builder for the engine (main loop)
    engine_builder: EngineBuilder,
    /// Middleware framework interface
    middleware_host: Arc<MiddlewareHost>,
    /// Messages waiting to be added to the conversation history.
    mailbox: Mutex<Mailbox>,
    /// Event sink back to the frontend or a parent agent.
    tx_event: EventSender,
    /// Collection of subtasks spawned from this.
    subtasks: Mutex<BTreeMap<String, SubTask>>,
    /// Type of user interface
    ui_kind: UiKind,
    /// Reference to the parent
    parent_agent: Option<Weak<Self>>,
    /// The project/session index the frontend opened, if any.
    session_store: Option<Arc<SessionStore>>,
    /// Additional slash commands that middleware can handle.
    ext_cmds: Mutex<Vec<ExtCmd>>,
}

impl AgentState {
    /// Fork the agent profile with a new identity, an empty mailbox, fresh
    /// middleware state, and no event sink; the caller wires where events go.
    pub(crate) fn fork_for_subagent(
        self: &Arc<Self>,
        basename: &str,
    ) -> Result<Self, anyhow::Error> {
        anyhow::ensure!(
            !basename.is_empty()
                && basename
                    .chars()
                    .all(|character| character.is_ascii_alphanumeric() || character == '_'),
            "sub-agent name must contain only ASCII letters, digits, or underscores"
        );

        Ok(Self {
            agent_id: generate_random_agent_id(basename),
            client: self.client.clone(),
            system_prompts: Arc::clone(&self.system_prompts),
            tool_activation: self.tool_activation.clone(),
            tool_services: self.tool_services.clone(),
            cwd: self.cwd.clone(),
            policy: self.policy.clone(),
            engine_builder: self.engine_builder.clone(),
            middleware_host: Arc::new(self.middleware_host.fresh()),
            mailbox: Mutex::new(Mailbox::default()),
            tx_event: EventSender::Null,
            subtasks: Mutex::new(BTreeMap::new()),
            ui_kind: UiKind::Unknown,
            parent_agent: Some(Arc::downgrade(self)),
            // Subagents are not listed.
            session_store: None,
            // Users cannot type slash commands to a sub-agent.
            ext_cmds: Mutex::new(Vec::new()),
        })
    }

    /// Create an agent with the default tool activation; see
    /// [`Self::with_tool_activation`] to choose another.
    pub fn new(client: LlmClient, cwd: &Path) -> Self {
        let (tx_event, _rx) = tokio::sync::mpsc::unbounded_channel();
        let middleware_config = middleware_config_from_cwd(cwd);
        let middleware_host = Arc::new(MiddlewareHost::from_config(
            client.clone(),
            cwd,
            &middleware_config,
        ));
        Self {
            agent_id: generate_random_agent_id("root"),
            client,
            system_prompts: Arc::from([Message::system(DEFAULT_SYSTEM_PROMPT)]),
            tool_activation: ToolActivation::default(),
            tool_services: ToolServiceActivation::default(),
            cwd: cwd.to_path_buf(),
            policy: Policy::strict(),
            engine_builder: EngineBuilder::builtin(),
            middleware_host,
            mailbox: Mutex::new(Mailbox::default()),
            tx_event: tx_event.into(),
            subtasks: Mutex::new(BTreeMap::new()),
            ui_kind: UiKind::Unknown,
            parent_agent: None,
            session_store: None,
            ext_cmds: Mutex::new(Vec::new()),
        }
    }

    #[cfg(test)]
    /// Returns default (most typical) agent state for tests.
    ///
    /// This function returns Arc for convenience.
    pub fn test_default(client: LlmClient) -> Arc<Self> {
        let (ret, _rx) = Self::test_default_with_event_rx(client);
        ret
    }

    #[cfg(test)]
    /// Returns default (most typical) agent state for tests.
    ///
    /// This function returns Arc for convenience.
    pub fn test_default_with_event_rx(client: LlmClient) -> (Arc<Self>, UnboundedReceiver<Event>) {
        let (tx_event, rx) = tokio::sync::mpsc::unbounded_channel();
        let cwd = PathBuf::new();
        let middleware_config = middleware_config_from_cwd(&cwd);
        let middleware_host = Arc::new(MiddlewareHost::from_config(
            client.clone(),
            &cwd,
            &middleware_config,
        ));
        (
            Arc::new(Self {
                agent_id: generate_random_agent_id("test"),
                client,
                system_prompts: Arc::from(vec![Message::system(DEFAULT_SYSTEM_PROMPT)]),
                tool_activation: ToolActivation::default(),
                tool_services: ToolServiceActivation::default(),
                cwd,
                policy: Policy::full_access(),
                engine_builder: EngineBuilder::builtin(),
                middleware_host,
                mailbox: Mutex::new(Mailbox::default()),
                tx_event: tx_event.into(),
                subtasks: Mutex::new(BTreeMap::new()),
                ui_kind: UiKind::Unknown,
                parent_agent: None,
                session_store: None,
                ext_cmds: Mutex::new(Vec::new()),
            }),
            rx,
        )
    }

    #[cfg(test)]
    /// Test agent state with an explicit cwd (so session transcripts land in
    /// the caller's temp dir) and middleware disabled.
    pub fn test_with_cwd_and_event_rx(
        client: LlmClient,
        cwd: &Path,
    ) -> (Arc<Self>, UnboundedReceiver<Event>) {
        let (tx_event, rx) = tokio::sync::mpsc::unbounded_channel();
        let disabled = crate::project_config::MiddlewareActivation {
            enabled: false,
            ..Default::default()
        };
        let middleware_host = Arc::new(MiddlewareHost::from_config(client.clone(), cwd, &disabled));
        (
            Arc::new(Self {
                agent_id: generate_random_agent_id("test"),
                client,
                system_prompts: Arc::from(vec![Message::system(DEFAULT_SYSTEM_PROMPT)]),
                tool_activation: ToolActivation::default(),
                tool_services: ToolServiceActivation::default(),
                cwd: cwd.to_path_buf(),
                policy: Policy::full_access(),
                engine_builder: EngineBuilder::builtin(),
                middleware_host,
                mailbox: Mutex::new(Mailbox::default()),
                tx_event: tx_event.into(),
                subtasks: Mutex::new(BTreeMap::new()),
                ui_kind: UiKind::Unknown,
                parent_agent: None,
                session_store: None,
                ext_cmds: Mutex::new(Vec::new()),
            }),
            rx,
        )
    }

    /// Current top-level agent profile: existing prompt, existing tools, and the
    /// caller-provided policy.
    pub fn default_with_client(client: LlmClient) -> Self {
        Self::new(client, Path::new(""))
            .with_tool_activation(&ToolActivation::load_global())
            .with_tool_services(&ToolServiceActivation::load_global())
    }

    /// Hide the tool named `name` from this agent and refuse calls to it.
    pub fn without_tool(mut self, name: &str) -> Self {
        self.tool_activation.disable_tool(name);
        self
    }

    pub fn with_cwd(mut self, cwd: &Path) -> Self {
        self.cwd = cwd.to_owned();
        let config = middleware_config_from_cwd(cwd);
        self.middleware_host = Arc::new(MiddlewareHost::from_config(
            self.client.clone(),
            cwd,
            &config,
        ));
        self
    }

    pub fn with_ui_kind(mut self, ui_kind: &UiKind) -> Self {
        self.ui_kind = ui_kind.clone();
        self
    }

    pub fn with_middleware_activation_config(mut self, config: MiddlewareActivation) -> Self {
        self.middleware_host = Arc::new(MiddlewareHost::from_config(
            self.client.clone(),
            &self.cwd,
            &config,
        ));
        self
    }

    pub(crate) fn refresh_middleware_host(mut self) -> Self {
        self.middleware_host = Arc::new(self.middleware_host.fresh());
        self
    }

    pub fn with_policy(mut self, policy: Policy) -> Self {
        self.policy = policy;
        self
    }

    /// Set which builtin and wasm tool modules the agent may see and call.
    ///
    /// Hosts call this with the activation they loaded so a toggle in
    /// settings reaches the next session; [`Self::default_with_client`]
    /// already applies [`ToolActivation::load_global`]. Cheap: the shared
    /// tool registry is filtered by it, never rebuilt.
    pub fn with_tool_activation(mut self, activation: &ToolActivation) -> Self {
        self.tool_activation = activation.clone();
        self
    }

    /// Set which services of the tool modules are on; see
    /// [`Self::with_tool_activation`].
    pub fn with_tool_services(mut self, services: &ToolServiceActivation) -> Self {
        self.tool_services = services.clone();
        self
    }

    pub fn with_engine_builder(mut self, new_builder: EngineBuilder) -> Self {
        self.engine_builder = new_builder;
        self
    }

    /// Index this agent's sessions in `store`.
    pub fn with_session_store(mut self, store: Arc<SessionStore>) -> Self {
        self.session_store = Some(store);
        self
    }

    pub fn session_store(&self) -> Option<&SessionStore> {
        self.session_store.as_deref()
    }

    pub(crate) fn with_event_sender<T>(mut self, tx_event: T) -> Self
    where
        T: Into<EventSender>,
    {
        self.tx_event = tx_event.into();
        self
    }

    pub fn with_system_prompts<M>(mut self, prompts: M) -> Self
    where
        M: AsRef<[Message]>,
    {
        self.system_prompts = Arc::from(prompts.as_ref());
        self
    }

    pub fn system_prompts(&self) -> &[Message] {
        &self.system_prompts
    }

    /// Get the stable identity of this agent.
    pub fn agent_id(&self) -> &str {
        &self.agent_id
    }

    /// Get extra commands supported by this agent.
    pub(crate) fn ext_cmds(&self) -> Vec<ExtCmd> {
        self.ext_cmds.lock().unwrap().clone()
    }

    pub(crate) fn open_mailbox(&self) {
        self.mailbox.lock().unwrap().open = true;
    }

    /// Initialize the parts of the agent state that require asking middleware.
    ///
    /// Currently this collects the slash commands offered by middleware.
    pub(crate) async fn initialize(&self) {
        let slash_commands = self
            .middleware_host
            .collect_ext_commands(&self.ui_kind)
            .await;
        *self.ext_cmds.lock().unwrap() = slash_commands;
    }

    /// Push a message to the mailbox if it is open.
    #[allow(clippy::result_large_err, reason = "ownership-recovery idiom.")]
    pub(crate) fn try_push_mail(
        &self,
        mail_type: MailType,
        message: Message,
    ) -> Result<(), Message> {
        let mut mailbox = self.mailbox.lock().unwrap();
        if !mailbox.open {
            return Err(message);
        }
        mailbox.messages.push((mail_type, message));
        drop(mailbox); // it's meaningless currently, just for silencing clippy false-positive.
        Ok(())
    }

    /// Take all messages from the mailbox.
    pub(crate) fn take_mail(&self) -> Vec<(MailType, Message)> {
        std::mem::take(&mut self.mailbox.lock().unwrap().messages)
    }

    /// Close the mailbox and return mail the finished turn did not read.
    pub(crate) fn close_and_take_mail(&self) -> Vec<(MailType, Message)> {
        let mut mailbox = self.mailbox.lock().unwrap();
        mailbox.open = false;
        std::mem::take(&mut mailbox.messages)
    }

    /// Remove unread steering mail by its client message id.
    pub(crate) fn take_steering(
        &self,
        client_message_id: &str,
    ) -> Option<(String, UserInputPayload)> {
        let mut mailbox = self.mailbox.lock().unwrap();
        let index = mailbox.messages.iter().position(|(kind, _)| {
            matches!(kind, MailType::Steering { input, .. } if input.client_message_id() == client_message_id)
        })?;
        let (kind, _) = mailbox.messages.remove(index);
        drop(mailbox);
        if let MailType::Steering {
            submission_id,
            input,
        } = kind
        {
            Some((submission_id, input))
        } else {
            None
        }
    }

    /// Get a snapshot of mailbox messages without removing them.
    pub(crate) fn peek_mail(&self) -> Vec<(MailType, Message)> {
        self.mailbox.lock().unwrap().messages.clone()
    }

    /// Close a mailbox if it is empty return an error otherwise.
    pub(crate) fn try_close_mailbox(&self) -> Result<(), ()> {
        let mut mailbox = self.mailbox.lock().unwrap();
        if !mailbox.messages.is_empty() {
            return Err(());
        }
        mailbox.open = false;
        drop(mailbox); // it's meaningless currently, just for silencing clippy false-positive.
        Ok(())
    }

    /// Specs of the tools this agent's activation enables.
    pub fn tool_specs(&self) -> Vec<ToolSpec> {
        // this needs copy because root_registry is a mutex and can be invalidated.
        root_registry()
            .specs(&self.tool_activation, &self.tool_services)
            .cloned()
            .collect()
    }

    /// Returns what kind of ops does this tool with `name` may perform.
    ///
    /// Empty for a tool this agent cannot call.
    pub fn declared_tool_capabilities(&self, name: &str) -> Vec<ToolCapability> {
        root_registry().declared_for(name, &self.tool_activation, &self.tool_services)
    }

    pub const fn policy(&self) -> &Policy {
        &self.policy
    }

    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    pub fn ui_kind(&self) -> &UiKind {
        &self.ui_kind
    }

    pub async fn dispatch_tool(
        self: Arc<Self>,
        name: &str,
        args: &str,
        cancel: &CancellationToken,
        session_id: &str,
    ) -> anyhow::Result<ToolOutput> {
        // Checked here, not only when listing specs: the model may still name
        // a tool that is off (from older history, or by guessing), and a
        // default-off module must stay uncallable.
        let tool = root_registry().get_impl(name, &self.tool_activation, &self.tool_services);
        let Some(tool) = tool else {
            anyhow::bail!("unknown tool: {name}")
        };
        // A parse failure flows into the caller's error-tool-result
        // path (the model sees it and can correct the call) — an
        // unwrap here panicked the whole turn task with no terminal.
        let args = ToolArgs::new(
            args,
            &self.cwd,
            &self.policy,
            cancel,
            Arc::clone(&self),
            session_id,
        )
        .context("parse tool arguments")?;
        tool.invoke(args).await
    }

    pub const fn engine_builder(&self) -> &EngineBuilder {
        &self.engine_builder
    }

    pub const fn client(&self) -> &LlmClient {
        &self.client
    }

    /// Whether something is still receiving this agent's events.
    ///
    /// Autonomous work checks this so a session nobody can see (or stop)
    /// cannot keep spending. False once a frontend's `Conversation` handle is
    /// dropped — a `/clear`, a respawn, or a closed session — or a parent
    /// agent's mailbox is gone.
    pub(crate) fn has_event_listener(&self) -> bool {
        self.tx_event.is_live()
    }

    pub fn emit(&self, id: &str, msg: crate::protocol::EventMsg) {
        drop(self.tx_event.send(Event {
            id: id.to_owned(),
            sender_id: self.agent_id.clone(),
            msg,
        }));
    }

    pub(crate) fn middleware_host(&self) -> &MiddlewareHost {
        self.middleware_host.as_ref()
    }

    /// Check whether a sub-task with the given ID is still running.
    pub(crate) fn is_sub_task_running(&self, subtask_id: &str) -> bool {
        self.subtasks
            .lock()
            .unwrap()
            .iter()
            .any(|(name, task)| name == subtask_id && !task.abort_handle.is_finished())
    }

    pub(crate) fn register_sub_task(
        &self,
        name: &str,
        sub_task: SubTask,
    ) -> Result<(), anyhow::Error> {
        let mut subtasks = self.subtasks.lock().unwrap();
        if subtasks.contains_key(name) {
            anyhow::bail!("sub-agent named {name:?} is already running");
        }
        subtasks.insert(name.to_owned(), sub_task);
        drop(subtasks);
        Ok(())
    }

    pub(crate) fn unregister_sub_task(&self, name: &str) -> Option<SubTask> {
        let mut subtasks = self.subtasks.lock().unwrap();
        let ret = subtasks.remove(name);
        drop(subtasks);
        ret
    }

    /// Spawn a sub-agent.
    pub fn spawn_sub_agent(
        self: &Arc<Self>,
        agent_state: &Arc<Self>,
        instruction: &str,
        deadline: Option<Duration>,
        cancel: &CancellationToken,
    ) -> Result<SubTaskJoinHandle, anyhow::Error> {
        if self.root_agent().sub_task_count() >= MAX_PARALLEL_TASKS {
            anyhow::bail!("failed to spawn sub-task: MAX_PARALLEL_TASKS ({MAX_PARALLEL_TASKS}) soft-limit reached. please try again later.");
        }
        let (start_tx, start_rx) = tokio::sync::oneshot::channel();
        let task = {
            let instruction = instruction.to_owned();
            let new_agent_state = Arc::clone(agent_state);
            let cancel = cancel.clone();
            let moved_self = Arc::clone(self);
            tokio::spawn(async move {
                start_rx.await.context("subagent start cancelled")?;
                let run = run_sub_agent(&new_agent_state, &instruction, &cancel);
                tokio::pin!(run);
                let agent_id = new_agent_state.agent_id();

                tokio::select! {
                    result = &mut run => {
                        moved_self.unregister_sub_task(agent_id);
                        if result.is_err() {
                            new_agent_state.emit("", EventMsg::TurnAborted);

                        }
                        result.map(|_| ()) // drop the value inside Ok.
                    },
                    () = cancel.cancelled() => {
                        log::warn!("subagent {} is cancelled.", agent_id);
                        moved_self.unregister_sub_task(agent_id);
                        // As described in the comment in `run_sub_agent`, empty string is
                        // tentatively used as a event sender id for sub-agents.
                        new_agent_state.emit("", EventMsg::TurnAborted);
                        anyhow::bail!("subagent cancelled");
                    },
                    () = tokio::time::sleep(deadline.unwrap_or(Duration::MAX)) => {
                        // Duration::MAX is not infinite acctually, but in this use case it's acceptable.
                        log::warn!("subagent {} deadline exceeded.", new_agent_state.agent_id());
                        moved_self.unregister_sub_task(agent_id);
                        new_agent_state.emit("", EventMsg::TurnAborted);
                        anyhow::bail!("deadline exceeded");
                    }
                }
            })
        };
        self.register_sub_task(
            agent_state.agent_id(),
            SubTask {
                abort_handle: task.abort_handle(),
                state: SubTaskState::SubAgent {
                    agent_state: Arc::clone(agent_state),
                },
            },
        )
        .inspect_err(|_| {
            task.abort();
        })?;
        start_tx
            .send(())
            .map_err(|()| anyhow::anyhow!("failed to start registered subagent"))?;

        Ok(task)
    }

    /// Abort all sub tasks.
    pub fn abort_sub_tasks(&self) {
        let mut tasks = BTreeMap::new();
        if let Ok(mut locked_tasks) = self.subtasks.lock() {
            std::mem::swap(locked_tasks.deref_mut(), &mut tasks);
        } else {
            log::warn!("sub-task dictionary is poisoned. skipping cleanup.");
            return;
        }

        for (_, sub_task) in tasks.into_iter() {
            log::warn!("sub-task [{}] is aborted.", sub_task.display_name());
            sub_task.abort_handle.abort();
        }
    }

    /// Get a weak reference to the parent agent.
    pub fn parent_agent(&self) -> Option<&Weak<Self>> {
        self.parent_agent.as_ref()
    }

    /// Get the root agent from a sub-agent.
    pub fn root_agent(self: &Arc<Self>) -> Arc<Self> {
        let mut cur: Arc<Self> = Arc::clone(self);
        loop {
            match cur.parent_agent() {
                None => break,
                Some(p) => {
                    if let Some(parent) = p.upgrade() {
                        cur = parent;
                    } else {
                        // TODO: This is not 100% correct, and it may better to emit error here
                        //       instead of returning an inaccurate value.
                        break;
                    }
                }
            }
        }
        cur
    }

    /// Recursively accumulate the number of subtasks of the agent (incl. the agent itself).
    pub fn sub_task_count(&self) -> usize {
        let Ok(subtasks) = self.subtasks.lock() else {
            log::warn!("subtask dictionary lock is poisoned, return 0.");
            return 0;
        };

        let mut count = 1;
        for subtask in subtasks.values() {
            match &subtask.state {
                SubTaskState::SubAgent { agent_state } => {
                    count += agent_state.sub_task_count();
                }
            }
        }
        drop(subtasks);
        count
    }
}

/// Run a turn with a specified sub-agent-state
pub(crate) async fn run_sub_agent(
    agent_state: &Arc<AgentState>,
    instruction: &str,
    cancel: &CancellationToken,
) -> Result<Arc<Session>, anyhow::Error> {
    let engine = agent_state
        .engine_builder()
        .build()
        .context("build sub-agent engine")?;
    let agent_id = agent_state.agent_id();
    let sub_session_id = format!("session_for_{agent_id}");
    let session = Arc::new(Session::new(&sub_session_id, Arc::clone(agent_state)).into_subagent());
    // TODO: The second argument of `run_single_turn` is an id of event sender. This concept is
    //       currently very confusing because for the top-level agent it is a submission id that is
    //       sequentially numbered in [`Submitted::submit`]. Here, for sub-agents, the event sender
    //       id is not checked at all. So we just use an empty str.
    engine
        .run_single_turn(
            Arc::clone(&session),
            String::new(),
            instruction.to_owned(),
            cancel,
        )
        .await?;
    Ok(session)
}

fn middleware_config_from_cwd(cwd: &Path) -> MiddlewareActivation {
    let config_path = project_config_path(cwd);
    MiddlewareActivation::load(&config_path).unwrap_or_else(|error| {
        log::warn!(
            "middleware config {}: {error}, all middlewares will be disabled",
            config_path.display()
        );
        MiddlewareActivation {
            enabled: false,
            module_activation_flags: Default::default(),
        }
    })
}

/// Generate a random identifier for a newly created agent.
fn generate_random_agent_id(basename: &str) -> String {
    format!("{}-{:016x}", basename, rand::random::<u64>())
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use tokio_util::sync::CancellationToken;

    use super::{AgentState, EventSender, MailType};
    use crate::client::message::Message;
    use crate::client::LlmClient;
    use crate::project_config::ToolActivation;
    use crate::protocol::{Event, EventMsg};

    #[test]
    fn subagent_fork_starts_with_an_empty_mailbox() {
        let state = AgentState::test_default(LlmClient::new_null());
        state.open_mailbox();
        assert!(state
            .try_push_mail(
                MailType::SubAgent {
                    sender_agent_id: String::new(),
                },
                Message::user("parent mail")
            )
            .is_ok());

        let fork = state.fork_for_subagent("test").unwrap();

        assert_ne!(fork.agent_id(), state.agent_id());
        assert!(fork.take_mail().is_empty());
        assert_eq!(state.peek_mail().len(), 1);
        assert_eq!(state.peek_mail().len(), 1);
        assert_eq!(state.take_mail().len(), 1);
    }

    /// A fork wired to nowhere must not leak its events (a child's terminal
    /// would end the parent's turn in the frontend).
    #[test]
    fn subagent_fork_emits_nothing_until_wired() {
        let (state, mut events) = AgentState::test_default_with_event_rx(LlmClient::new_null());

        let fork = state.fork_for_subagent("test").unwrap();
        fork.emit("", EventMsg::TurnComplete);

        assert!(events.try_recv().is_err());
    }

    #[test]
    fn subagent_fork_gets_its_own_middleware_state() {
        let state = AgentState::test_default(LlmClient::new_null());

        let fork = state.fork_for_subagent("test").unwrap();

        assert!(!Arc::ptr_eq(&state.middleware_host, &fork.middleware_host));
    }

    #[test]
    fn new_agent_states_receive_random_ids() {
        let first = AgentState::test_default(LlmClient::new_null());
        let second = AgentState::test_default(LlmClient::new_null());
        assert_ne!(first.agent_id(), second.agent_id());
    }

    #[test]
    fn emitted_events_identify_the_sender() {
        let (state, mut events) = AgentState::test_default_with_event_rx(LlmClient::new_null());

        state.emit("submission", crate::protocol::EventMsg::TurnStarted);

        let event = events.try_recv().unwrap();
        assert_eq!(event.id, "submission");
        assert_eq!(event.sender_id, state.agent_id());
    }

    #[test]
    fn agent_mailbox_ignores_empty_agent_messages() {
        let state = AgentState::test_default(LlmClient::new_null());
        state.open_mailbox();
        let sender = EventSender::AgentMailbox(Arc::downgrade(&state));

        sender
            .send(Event {
                id: "subtask".to_owned(),
                sender_id: "agent-child".to_owned(),
                msg: EventMsg::AgentMessage {
                    text: " \n".to_owned(),
                    response_id: None,
                },
            })
            .unwrap();

        assert!(state.take_mail().is_empty());
    }

    #[test]
    fn sub_agent_mail_keeps_its_author() {
        let state = AgentState::test_default(LlmClient::new_null());
        state.open_mailbox();
        let sender = EventSender::AgentMailbox(Arc::downgrade(&state));

        for msg in [
            EventMsg::AgentMessage {
                text: "child report".to_owned(),
                response_id: None,
            },
            EventMsg::TurnComplete,
            EventMsg::Error {
                message: "failed".to_owned(),
                error_code: String::new(),
                params: serde_json::Value::Null,
            },
        ] {
            sender
                .send(Event {
                    id: "subtask".to_owned(),
                    sender_id: "agent-child".to_owned(),
                    msg,
                })
                .unwrap();
        }

        let mail = state.take_mail();
        assert_eq!(mail.len(), 3);
        for (_, message) in mail {
            assert_eq!(message.role, "user");
            assert_eq!(message.author.as_deref(), Some("agent-child"));
            assert!(!message.is_user_input());
        }
    }

    /// Malformed tool-call arguments produce an ERROR the caller feeds back
    /// to the model — the old `.unwrap()` panicked the turn task instead,
    /// leaving the submission unresolved forever.
    #[tokio::test]
    async fn malformed_tool_args_error_instead_of_panicking() {
        let state = AgentState::test_default(LlmClient::new_null());
        let err = state
            .dispatch_tool("bash", "not json at all", &CancellationToken::new(), "s")
            .await
            .expect_err("bad args must be an error");
        assert!(format!("{err:#}").contains("parse tool arguments"));
    }

    /// A tool the agent's activation turns off is hidden from the model and
    /// refused when called anyway, while other agents keep it.
    #[tokio::test]
    async fn disabled_tool_is_neither_listed_nor_dispatched() {
        let mut continue_off = ToolActivation::default();
        continue_off.set_module_enabled("@std/continue".to_owned(), false);
        let state = Arc::new(
            AgentState::new(LlmClient::new_null(), Path::new(""))
                .with_tool_activation(&continue_off),
        );

        assert!(state
            .tool_specs()
            .iter()
            .all(|spec| spec.name() != "continue"));
        let err = Arc::clone(&state)
            .dispatch_tool("continue", "{}", &CancellationToken::new(), "s")
            .await
            .expect_err("a disabled tool must not run");
        assert!(format!("{err:#}").contains("unknown tool"), "{err:#}");

        let other = AgentState::test_default(LlmClient::new_null());
        assert!(other
            .tool_specs()
            .iter()
            .any(|spec| spec.name() == "continue"));
    }

    /// The embedded skills loader offers each project skill as `/skill-id`.
    #[tokio::test]
    async fn initialize_collects_slash_commands_from_middleware() {
        let cwd = tempfile::tempdir().unwrap();
        let skill_dir = cwd.path().join(".agents/skills/demo");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: demo\ndescription: A demo skill.\n---\nbody",
        )
        .unwrap();
        let state = AgentState::new(LlmClient::new_null(), cwd.path());

        state.initialize().await;

        // The builtin skills are `user-invocable: false`, so only `demo` is listed.
        let ext_cmds = state.ext_cmds.lock().unwrap();
        assert_eq!(ext_cmds.len(), 1, "{ext_cmds:?}");
        assert_eq!(ext_cmds[0].name, "demo");
        assert_eq!(ext_cmds[0].descriptions[""], "A demo skill.");
        assert_eq!(ext_cmds[0].module_id, "@std/skills-loader");
    }

    /// Symlinked skill directories (and symlinked `skills` containers) pointing
    /// outside the preopened roots are discovered as `/skill-id` commands.
    #[cfg(unix)]
    #[tokio::test]
    async fn initialize_collects_slash_commands_from_symlinked_skills() {
        let cwd = tempfile::tempdir().unwrap();
        let external = tempfile::tempdir().unwrap();

        let linked_skill_target = external.path().join("repo/linked-skill");
        std::fs::create_dir_all(&linked_skill_target).unwrap();
        std::fs::write(
            linked_skill_target.join("SKILL.md"),
            "---\nname: linked-skill\ndescription: A symlinked skill.\n---\nlinked body",
        )
        .unwrap();
        std::fs::create_dir_all(cwd.path().join(".agents/skills")).unwrap();
        std::os::unix::fs::symlink(
            &linked_skill_target,
            cwd.path().join(".agents/skills/linked-skill"),
        )
        .unwrap();

        let linked_container_target = external.path().join("shared-skills");
        let container_skill = linked_container_target.join("from-container");
        std::fs::create_dir_all(&container_skill).unwrap();
        std::fs::write(
            container_skill.join("SKILL.md"),
            "---\nname: from-container\ndescription: Skill inside symlinked skills dir.\n---\ncontainer body",
        )
        .unwrap();
        std::fs::create_dir_all(cwd.path().join(".sakana")).unwrap();
        std::os::unix::fs::symlink(&linked_container_target, cwd.path().join(".sakana/skills"))
            .unwrap();

        let state = AgentState::new(LlmClient::new_null(), cwd.path());
        state.initialize().await;

        let names: Vec<String> = state
            .ext_cmds
            .lock()
            .unwrap()
            .iter()
            .map(|cmd| cmd.name.clone())
            .collect();
        assert_eq!(names, vec!["from-container", "linked-skill"]);
    }

    #[tokio::test]
    async fn completed_subagent_releases_its_task_slot() {
        let state = AgentState::test_default(LlmClient::new_null());
        let subagent = Arc::new(state.fork_for_subagent("test").unwrap());

        let task = state
            .spawn_sub_agent(
                &subagent,
                "finish immediately",
                None,
                &CancellationToken::new(),
            )
            .unwrap();
        task.await.unwrap().unwrap();

        assert_eq!(state.sub_task_count(), 1);
    }
}
