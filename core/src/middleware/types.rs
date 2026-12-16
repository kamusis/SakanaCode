//! Schema-generated wire types for the runtime Wasm middleware boundary.

use std::num::NonZeroU64;

use crate::client::LlmClient;

#[allow(clippy::all, dead_code, missing_docs)]
mod generated {
    typify::import_types!(
        schema = "protocol/middleware-api.v0.json",
        derives = [::ts_rs::TS],
        patch = {
            Message = { rename = "MiddlewareMessage" },
        },
        replace = {
            Attachment = crate::protocol::Attachment,
        },
    );
}

pub use generated::MiddlewareMessage as Message;
pub use generated::*;

impl Message {
    pub fn system<T: Into<String>>(content: T) -> Self {
        Self::text("system", content)
    }

    pub fn user<T: Into<String>>(content: T) -> Self {
        Self::text("user", content)
    }

    pub fn assistant<T: Into<String>>(content: T) -> Self {
        Self::text("assistant", content)
    }

    pub fn with_tool_calls<I: IntoIterator<Item = ToolCall>>(mut self, tool_calls: I) -> Self {
        self.tool_calls = Some(tool_calls.into_iter().collect());
        self
    }

    pub fn with_response_items<I: IntoIterator<Item = serde_json::Value>>(
        mut self,
        response_items: I,
    ) -> Self {
        self.response_items = response_items.into_iter().collect();
        self
    }

    fn text(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.to_owned(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
            response_items: Vec::new(),
            attachments: vec![],
            is_cmd: false,
        }
    }
}

impl ToolDefinitionSummary {
    pub fn new<T: Into<String>>(name: T) -> Self {
        Self { name: name.into() }
    }
}

impl ModelMetadata {
    /// Describe `id` with the owning provider's catalog entry.
    fn from_catalog(id: &str) -> Option<Self> {
        let entry = crate::model_catalog::lookup(id)?;
        Some(Self {
            id: entry.id,
            context_window: entry.context_window.and_then(NonZeroU64::new),
            is_representative: entry.is_representative,
            is_preferred: entry.is_preferred,
            disabled: entry.disabled,
        })
    }
}

impl MiddlewareContext {
    /// Fill in the active model's facts from `client`.
    ///
    /// When a model absent from the provider catalog is given, it returns a
    /// metadata that only contains `id` and `disabled == true`.
    pub(crate) fn with_model(mut self, client: &LlmClient) -> Self {
        let model_id = client.model_id();
        let catalog_id = client.catalog_model_id();
        self.active_model = model_id.map(str::to_owned);
        self.active_model_metadata = model_id.map(|id| {
            catalog_id
                .as_deref()
                .and_then(ModelMetadata::from_catalog)
                .unwrap_or_else(|| ModelMetadata {
                    id: id.to_owned(),
                    context_window: None,
                    is_representative: None,
                    is_preferred: None,
                    disabled: true,
                })
        });
        self.reasoning_effort = client.reasoning_effort().map(str::to_owned);
        self
    }
}

impl MiddlewareEventPayload {
    pub fn turn_start(input: String, history_message_count: u32) -> Self {
        TurnStartPayload {
            history_message_count,
            input,
            point: TurnStartPayloadPoint::TurnStart,
        }
        .into()
    }

    pub fn turn_end(
        final_reply: Option<Message>,
        history_message_count: u32,
        context_tokens: u64,
        cumulative_usage: TokenUsageSummary,
    ) -> Self {
        TurnEndPayload {
            context_tokens,
            cumulative_usage: Some(cumulative_usage),
            final_reply,
            history_message_count,
            point: TurnEndPayloadPoint::TurnEnd,
        }
        .into()
    }

    pub fn turn_cancel(
        last_reply: Option<Message>,
        history_message_count: u32,
        context_tokens: u64,
        cumulative_usage: TokenUsageSummary,
    ) -> Self {
        TurnCancelPayload {
            context_tokens,
            cumulative_usage: Some(cumulative_usage),
            history_message_count,
            last_reply,
            point: TurnCancelPayloadPoint::TurnCancel,
        }
        .into()
    }

    pub fn model_before_call(messages: Vec<Message>, tools: Vec<ToolDefinitionSummary>) -> Self {
        ModelBeforeCallPayload {
            messages,
            point: ModelBeforeCallPayloadPoint::ModelBeforeCall,
            tools,
        }
        .into()
    }

    pub fn model_after_response(reply: Message) -> Self {
        ModelAfterResponsePayload {
            point: ModelAfterResponsePayloadPoint::ModelAfterResponse,
            reply,
        }
        .into()
    }

    pub fn tool_before_execute(
        tool_name: String,
        tool_input: String,
        capabilities: Vec<ToolCapability>,
        call_id: Option<String>,
    ) -> Self {
        ToolBeforeExecutePayload {
            call_id,
            capabilities,
            point: ToolBeforeExecutePayloadPoint::ToolBeforeExecute,
            tool_input,
            tool_name,
        }
        .into()
    }

    #[allow(clippy::too_many_arguments, reason = "one argument per payload field")]
    pub fn tool_after_execute(
        tool_name: String,
        tool_input: String,
        tool_result: String,
        result_edit_log: Vec<ToolResultEdit>,
        success: bool,
        used: Vec<ToolCapability>,
        media: Vec<MediaMeta>,
        call_id: Option<String>,
    ) -> Self {
        ToolAfterExecutePayload {
            call_id,
            media,
            point: ToolAfterExecutePayloadPoint::ToolAfterExecute,
            result_edit_log,
            success,
            tool_input,
            tool_name,
            tool_result,
            used,
        }
        .into()
    }
}

impl ToolResultEdit {
    /// `edit_kind_code` of a result shortened to an output limit.
    pub(crate) const TRUNCATED: &str = "truncated";
    /// `edit_kind_code` of the note that an attachment the tool returned was dropped.
    pub(crate) const ATTACHMENT_DROPPED: &str = "attachment_dropped";
    /// `edit_kind_code` of a redaction that removed at least one image.
    pub(super) const MEDIA_REDACTED: &str = "media_redacted";
    /// `edit_kind_code` of a rewrite whose module named none.
    pub(super) const REWRITTEN: &str = "rewritten";

    /// A change the host made itself.
    pub(crate) fn by_host(edit_kind_code: &str) -> Self {
        Self {
            actor: "host".to_owned(),
            description: None,
            edit_kind_code: edit_kind_code.to_owned(),
        }
    }
}

impl From<&crate::client::message::Message> for Message {
    fn from(message: &crate::client::message::Message) -> Self {
        Self::from(message.clone())
    }
}

impl From<crate::client::message::Message> for Message {
    fn from(message: crate::client::message::Message) -> Self {
        Self {
            role: message.role,
            content: message.content,
            tool_calls: message.tool_calls.map(|calls| {
                calls
                    .into_iter()
                    .map(|call| ToolCall {
                        id: call.id,
                        type_: call.kind,
                        function: FunctionCall {
                            name: call.function.name,
                            arguments: call.function.arguments,
                        },
                    })
                    .collect()
            }),
            tool_call_id: message.tool_call_id,
            response_items: message.response_items,
            attachments: message.attachments,
            is_cmd: message.is_cmd,
        }
    }
}

impl From<Message> for crate::client::message::Message {
    fn from(message: Message) -> Self {
        Self {
            role: message.role,
            content: message.content,
            attachments: message.attachments,
            tool_output_attachments: Vec::new(),
            exit_code: None,
            tool_calls: message.tool_calls.map(|calls| {
                calls
                    .into_iter()
                    .map(|call| crate::client::protocol::ToolCall {
                        id: call.id,
                        kind: call.type_,
                        function: crate::client::protocol::FunctionCall {
                            name: call.function.name,
                            arguments: call.function.arguments,
                        },
                    })
                    .collect()
            }),
            tool_call_id: message.tool_call_id,
            response_items: message.response_items,
            response_id: None,
            author: None,
            is_cmd: message.is_cmd,
        }
    }
}

impl From<crate::tools::ToolCapability> for ToolCapability {
    fn from(cap: crate::tools::ToolCapability) -> Self {
        use crate::tools::ToolCapability as Internal;
        match cap {
            Internal::FsRead => Self::FsRead,
            Internal::FsWrite => Self::FsWrite,
            Internal::ProcessExec => Self::ProcessExec,
            Internal::Network => Self::Network,
            Internal::ScreenCapture => Self::ScreenCapture,
            Internal::HostInput => Self::HostInput,
        }
    }
}

impl From<crate::tools::media::MediaMeta> for MediaMeta {
    fn from(meta: crate::tools::media::MediaMeta) -> Self {
        Self {
            mime: meta.mime,
            encoded_bytes: u64::from(meta.encoded_bytes),
            decoded_bytes: u64::from(meta.decoded_bytes),
            width: u64::from(meta.width),
            height: u64::from(meta.height),
            sha256: meta.sha256,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::middleware::{KNOWN_MIDDLEWARE_ACTIONS, STANDARD_MIDDLEWARE_HOOKS};
    use serde_json::json;
    use ts_rs::TS;

    /// Middleware sees which user message was a slash command, and a rewritten
    /// request keeps the mark.
    #[test]
    fn command_flag_crosses_the_middleware_boundary_both_ways() {
        let mut command = crate::client::message::Message::user("/demo now");
        command.is_cmd = true;

        let seen = Message::from(&command);
        assert!(seen.is_cmd);
        assert_eq!(serde_json::to_value(&seen).unwrap()["is_cmd"], true);
        assert!(crate::client::message::Message::from(seen).is_cmd);

        let plain = Message::from(&crate::client::message::Message::user("hello"));
        assert!(!plain.is_cmd);
    }

    #[test]
    fn standard_hooks_are_plain_wire_strings() {
        assert!(STANDARD_MIDDLEWARE_HOOKS.contains(&"turn.start"));
        assert!(STANDARD_MIDDLEWARE_HOOKS.contains(&"turn.end"));
        assert!(STANDARD_MIDDLEWARE_HOOKS.contains(&"model.before_call"));
        assert!(!STANDARD_MIDDLEWARE_HOOKS.contains(&"custom.point"));
    }

    /// A middleware sees a message's attachments as records, never the bytes
    /// loaded for a request, and a rewritten message keeps them.
    #[test]
    fn a_message_keeps_its_attachments_across_the_middleware_boundary() {
        let mut message = crate::client::message::Message::user("look");
        message.attachments = vec![crate::protocol::Attachment {
            name: "shot.png".to_owned(),
            mime: "image/png".to_owned(),
            size: 8,
            sha256: "ab".repeat(32),
            path: Some(".sakana/sessions/s.files/abababab-shot.png".to_owned()),
            data_url: "data:image/png;base64,AA".to_owned(),
        }];

        let wire = serde_json::to_value(Message::from(&message)).unwrap();
        assert_eq!(wire["attachments"][0]["name"], "shot.png");
        assert!(wire["attachments"][0].get("data_url").is_none());
        assert!(wire.get("images").is_none());

        let rewritten: Message = serde_json::from_value(wire).unwrap();
        let back = crate::client::message::Message::from(rewritten);
        assert_eq!(back.attachments[0].path, message.attachments[0].path);
        assert!(back.attachments[0].data_url.is_empty());
    }

    #[test]
    fn actions_deserialize_from_spec_shapes() {
        let action: MiddlewareAction = serde_json::from_value(json!({
            "type": "model.system.append",
            "content": "be small"
        }))
        .unwrap();
        assert_eq!(action.action_type(), "model.system.append");

        let decision: MiddlewareAction = serde_json::from_value(json!({
            "type": "tool.decision",
            "decision": "deny",
            "reason": "no rm -rf"
        }))
        .unwrap();
        let MiddlewareAction::ToolDecisionAction(decision) = decision else {
            panic!("expected tool.decision");
        };
        assert_eq!(decision.decision, ToolDecision::Deny);
        assert_eq!(decision.reason.as_deref(), Some("no rm -rf"));
    }

    #[test]
    fn event_envelope_keeps_the_state_snapshot() {
        let envelope = MiddlewareEventEnvelope {
            plugin_api: MiddlewareEventEnvelopePluginApi::SakanacodeMiddlewareV0,
            invocation_id: "inv-1".into(),
            session_id: "session-1".into(),
            turn_id: Some("turn-1".into()),
            point: MiddlewarePoint::TurnStart,
            module_id: "@test/state".into(),
            timestamp_ms: 0,
            payload: MiddlewareEventPayload::turn_start("hello".into(), 0),
            runtime: MiddlewareContext {
                cwd: "/work".into(),
                home: "/home/user".into(),
                active_model: None,
                active_model_metadata: None,
                reasoning_effort: None,
                is_subagent: false,
                ui_kind: "cli".into(),
                compaction_count: 0,
                session_title: String::new(),
            },
            limits: MiddlewareLimits {
                timeout_ms: 1_000,
                max_output_bytes: 4_096,
            },
            state: json!({"count": 3}),
        };

        let event_json = serde_json::to_value(envelope).unwrap();
        assert_eq!(event_json["state"], json!({"count": 3}));
        assert_eq!(event_json["point"], "turn.start");
        assert_eq!(event_json["payload"]["point"], "turn_start");
    }

    #[test]
    fn context_reports_the_active_model_and_effort() {
        let client =
            LlmClient::new_http("https://example.invalid", "key", "model-not-in-the-catalog")
                .with_reasoning_effort("high");
        let context = MiddlewareContext {
            cwd: "/work".into(),
            home: "/home/user".into(),
            active_model: None,
            active_model_metadata: None,
            reasoning_effort: None,
            is_subagent: false,
            ui_kind: "cli".into(),
            compaction_count: 0,
            session_title: String::new(),
        }
        .with_model(&client);
        assert_eq!(
            context.active_model.as_deref(),
            Some("model-not-in-the-catalog")
        );
        let metadata = context
            .active_model_metadata
            .as_ref()
            .expect("an unknown model still reports its id");
        assert_eq!(metadata.id, "model-not-in-the-catalog");
        assert_eq!(metadata.context_window, None);
        assert_eq!(context.reasoning_effort.as_deref(), Some("high"));
        let wire = serde_json::to_value(&context).unwrap();
        assert_eq!(
            wire["active_model_metadata"]["id"],
            "model-not-in-the-catalog"
        );

        let context = MiddlewareContext {
            cwd: "/work".into(),
            home: "/home/user".into(),
            active_model: None,
            active_model_metadata: None,
            reasoning_effort: None,
            is_subagent: false,
            ui_kind: "cli".into(),
            compaction_count: 0,
            session_title: String::new(),
        }
        .with_model(&LlmClient::new_null());
        assert!(context.active_model.is_none());
        assert!(context.active_model_metadata.is_none());
        assert!(context.reasoning_effort.is_none());
        let wire = serde_json::to_value(&context).unwrap();
        assert!(wire.get("active_model_metadata").is_none());
    }

    #[test]
    fn model_rewrite_actions_round_trip() {
        let request: MiddlewareAction = serde_json::from_value(json!({
            "type": "model.request.rewrite",
            "messages": [
                {"role": "system", "content": "clamped"},
                {
                    "role": "assistant",
                    "content": "continue",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "continue", "arguments": "{}"}
                    }],
                    "response_items": [{"type": "reasoning", "id": "rs_1"}]
                }
            ]
        }))
        .unwrap();
        let MiddlewareAction::ModelRequestRewrite(request) = request else {
            panic!("expected model.request.rewrite");
        };
        assert_eq!(request.messages[0].role, "system");
        assert_eq!(
            request.messages[1].tool_calls.as_ref().unwrap()[0].id,
            "call_1"
        );

        let response: MiddlewareAction = serde_json::from_value(json!({
            "type": "model.response.rewrite",
            "message": {"role": "assistant", "content": "redacted"}
        }))
        .unwrap();
        assert_eq!(response.action_type(), "model.response.rewrite");
    }

    #[test]
    fn model_after_response_payload_round_trips() {
        let payload = MiddlewareEventPayload::model_after_response(
            Message::assistant("hello")
                .with_tool_calls([ToolCall {
                    id: "call_1".into(),
                    type_: "function".into(),
                    function: FunctionCall {
                        name: "continue".into(),
                        arguments: "{}".into(),
                    },
                }])
                .with_response_items([json!({"type": "reasoning", "id": "rs_1"})]),
        );
        let value = serde_json::to_value(&payload).unwrap();
        assert_eq!(value["point"], "model_after_response");

        let back: MiddlewareEventPayload = serde_json::from_value(value).unwrap();
        let MiddlewareEventPayload::ModelAfterResponsePayload(back) = back else {
            panic!("expected model_after_response");
        };
        assert_eq!(back.reply.tool_calls.unwrap()[0].function.name, "continue");
    }

    #[test]
    fn optional_tool_call_id_stays_optional() {
        let before: ToolBeforeExecutePayload = serde_json::from_value(json!({
            "point": "tool_before_execute",
            "tool_name": "bash",
            "tool_input": "{}"
        }))
        .unwrap();
        assert_eq!(before.call_id, None);

        let after: ToolAfterExecutePayload = serde_json::from_value(json!({
            "point": "tool_after_execute",
            "tool_name": "bash",
            "tool_input": "{}",
            "tool_result": "ok",
            "success": true,
            "call_id": "call_1"
        }))
        .unwrap();
        assert_eq!(after.call_id.as_deref(), Some("call_1"));
    }

    #[test]
    fn known_action_inventory_matches_generated_actions() {
        for action in [
            "model.system.append",
            "model.user.inject",
            "model.system.replace",
            "model.request.rewrite",
            "model.tool.inject",
            "model.response.rewrite",
            "model.short_circuit",
            "tool.input.rewrite",
            "tool.short_circuit",
            "tool.result.rewrite",
            "tool.decision",
            "session.title.set",
        ] {
            assert!(KNOWN_MIDDLEWARE_ACTIONS.contains(&action));
        }
    }

    #[test]
    fn export_bindings_middleware_types() {
        MiddlewareEventEnvelope::export_all().unwrap();
        MiddlewareModuleResponse::export_all().unwrap();
        ExtCmd::export_all().unwrap();
    }
}
