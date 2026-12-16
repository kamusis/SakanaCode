//! Retry policy and backoff for transient LLM API failures.
//!
//! A thin facade over `tokio-retry2`: this module owns the policy (schedule
//! and environment override), retry progress notification, and cancellation.

use std::borrow::Borrow;
use std::sync::{Arc, Mutex};

use tokio_util::sync::CancellationToken;

use super::error::LlmError;
use super::message::{Message, Reply};
use super::protocol::ToolSpec;
use super::{LlmClient, LlmStreamHandler, LlmStreamOutput};
use crate::constants::llm_api::{DEFAULT_MAX_RETRIES, MAX_RETRY_BACKOFF};
use crate::retry::{run_with_retry, Schedule, StdSchedule};

/// The standard retry schedule for Sakana Code.
fn retry_schedule(max_retries: usize) -> StdSchedule {
    // Claude Code's schedule: 10 retries from a 500 ms base, doubling to a
    // 32 s cap, each delay stretched by up to 25% jitter (~2m40s–3m20s of
    // waiting in total).
    StdSchedule::from_millis(500)
        .with_factor(2.0)
        .with_max_duration(MAX_RETRY_BACKOFF)
        .with_mul_jitter(1.0, 1.25)
        .with_max_attempts(max_retries)
}

#[cfg(test)]
pub fn fast_retry_schedule(max_retries: usize) -> StdSchedule {
    StdSchedule::from_millis(1)
        .with_factor(2.0)
        .with_max_duration(MAX_RETRY_BACKOFF)
        .with_max_attempts(max_retries)
}

/// The default policy with `SAKANA_MAX_RETRIES` honored when set.
fn from_env() -> StdSchedule {
    let max_retries = std::env::var("SAKANA_MAX_RETRIES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_MAX_RETRIES);
    retry_schedule(max_retries)
}

/// Retriable client type implementing LlmClient.
#[derive(Clone, Debug)]
pub struct Retryable {
    inner: Box<LlmClient>,
    retry_schedule: StdSchedule,
}

impl Retryable {
    /// Wrap a client with the retry policy configured for this process.
    pub fn new(inner: LlmClient) -> Self {
        Self::from_parts(Box::new(inner), from_env())
    }

    /// Wrap a client with an explicit retry policy.
    pub const fn from_parts(inner: Box<LlmClient>, retry_schedule: StdSchedule) -> Self {
        Self {
            inner,
            retry_schedule,
        }
    }

    pub fn stream<'a, H>(
        &'a self,
        messages: &[Message],
        tools: &[ToolSpec],
        handler: H,
        cancel: &CancellationToken,
    ) -> LlmStreamOutput<'a, Result<Reply, LlmError>>
    where
        H: LlmStreamHandler + 'a,
    {
        let handler: Arc<Mutex<dyn LlmStreamHandler>> = Arc::new(Mutex::new(handler));
        let mut handler_on_retry: Arc<Mutex<dyn LlmStreamHandler>> = Arc::clone(&handler);

        let messages = messages.to_vec();
        let tools = tools.to_vec();
        let cancel = cancel.clone();
        let max_attempts = self.retry_schedule.max_attempts();
        let retry_schedule = self.retry_schedule.clone();

        Box::pin(async move {
            run_with_retry(
                &retry_schedule,
                &cancel,
                |err, _nretry, delay| {
                    handler_on_retry.on_retry(err, delay, max_attempts);
                    true
                },
                || {
                    self.inner
                        .stream(&messages, &tools, Arc::clone(&handler), &cancel)
                },
            )
            .await
            .unwrap_or_else(|_| Ok(Reply::cancelled_empty()))
        })
    }

    pub fn model_id(&self) -> Option<&str> {
        self.inner.model_id()
    }

    pub fn provider_id(&self) -> Option<&str> {
        self.inner.provider_id()
    }

    pub fn with_provider_id(self, provider_id: &str) -> Self {
        Self {
            inner: Box::new(self.inner.with_provider_id(provider_id)),
            ..self
        }
    }

    pub fn reasoning_effort(&self) -> Option<&str> {
        self.inner.reasoning_effort()
    }

    pub fn with_reasoning_effort(self, effort: &str) -> Self
    where
        Self: Sized,
    {
        Self {
            inner: Box::new(self.inner.with_reasoning_effort(effort)),
            ..self
        }
    }

    pub fn with_model(self, model: &str) -> Self {
        Self {
            inner: Box::new(self.inner.with_model(model)),
            ..self
        }
    }

    pub fn with_session_id(self, session_id: &str) -> Self {
        Self {
            inner: Box::new(self.inner.with_session_id(session_id)),
            ..self
        }
    }

    pub fn with_client_name(self, name: &str) -> Self {
        Self {
            inner: Box::new(self.inner.with_client_name(name)),
            ..self
        }
    }

    pub fn web_search(&self) -> Option<bool> {
        self.inner.web_search()
    }

    pub fn with_web_search(self, enabled: bool) -> Self {
        Self {
            inner: Box::new(self.inner.with_web_search(enabled)),
            ..self
        }
    }

    /// Forward request metadata to the wrapped client.
    pub fn with_metadata<I, P, K, V>(self, metadata: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Borrow<(K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        Self {
            inner: Box::new(self.inner.with_metadata(metadata)),
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Duration;

    /// The effort reaches the wrapped client from outside the wrapper, so
    /// callers never have to configure the inner client before wrapping it.
    #[test]
    fn reasoning_effort_forwards_through_the_wrapper() {
        let wrapped = Retryable::new(LlmClient::new_http("http://x", "k", "m"))
            .with_reasoning_effort("xhigh");
        assert_eq!(wrapped.inner.reasoning_effort(), Some("xhigh"));
        // Blank clears it back to the provider default.
        let cleared = wrapped.with_reasoning_effort("  ");
        assert_eq!(cleared.inner.reasoning_effort(), None);
    }

    type RetryEvent = (Duration, Option<usize>);

    #[derive(Clone, Default)]
    struct RetryRecorder {
        events: Arc<Mutex<Vec<RetryEvent>>>,
        cancel: Option<CancellationToken>,
    }

    impl RetryRecorder {
        fn cancelling(cancel: CancellationToken) -> Self {
            Self {
                cancel: Some(cancel),
                ..Self::default()
            }
        }

        fn events(&self) -> Vec<RetryEvent> {
            self.events.lock().expect("retry events lock").clone()
        }
    }

    impl LlmStreamHandler for RetryRecorder {
        fn on_retry(
            &mut self,
            _err: &LlmError,
            retry_delay: Duration,
            max_attempts: Option<usize>,
        ) {
            self.events
                .lock()
                .expect("retry events lock")
                .push((retry_delay, max_attempts));
            if let Some(cancel) = &self.cancel {
                cancel.cancel();
            }
        }
    }

    fn retryable_error() -> LlmError {
        LlmError::Stream("stream ended before the response completed".to_owned())
    }

    #[test]
    fn backoff_doubles_within_jitter_bounds() {
        let delays: Vec<Duration> = retry_schedule(10).delays().collect();
        for (i, nominal_ms) in [(0usize, 500f64), (1, 1000.0), (2, 2000.0), (3, 4000.0)] {
            let d = delays[i].as_secs_f64() * 1000.0;
            assert!(
                (nominal_ms..=nominal_ms * 1.25).contains(&d),
                "retry {}: {d} ms outside +25% of {nominal_ms} ms",
                i + 1
            );
        }
    }

    /// From retry 7 on, the nominal delay stays capped at 32 s (32–40 s
    /// after jitter).
    #[test]
    fn backoff_caps_at_thirty_two_seconds() {
        let delays: Vec<Duration> = retry_schedule(10).delays().collect();
        assert_eq!(delays.len(), 10);
        for (i, d) in delays.iter().enumerate().skip(6) {
            assert!(
                (Duration::from_secs(32)..=Duration::from_secs(40)).contains(d),
                "retry {}: {d:?} outside the 32–40 s cap",
                i + 1
            );
        }
    }

    /// Honor a provider's requested delay and report the delay actually used.
    #[tokio::test]
    async fn retry_after_takes_precedence_over_backoff() {
        let recorder = RetryRecorder::default();
        let client = LlmClient::new_flaky_mock(
            1,
            LlmError::from_http_status(429, String::new(), Some(Duration::from_millis(30))),
            "recovered",
        )
        .with_retry_schedule(fast_retry_schedule(1));

        let reply = client
            .stream(&[], &[], recorder.clone(), &CancellationToken::new())
            .await
            .expect("the retry must succeed");

        assert_eq!(reply.message().content.as_deref(), Some("recovered"));
        assert_eq!(
            recorder.events(),
            vec![(Duration::from_millis(30), Some(1))]
        );
    }

    #[tokio::test]
    async fn fatal_errors_are_not_retried() {
        let recorder = RetryRecorder::default();
        let client = LlmClient::new_flaky_mock(
            1,
            LlmError::from_http_status(400, "bad request".to_owned(), None),
            "must not retry",
        )
        .with_retry_schedule(fast_retry_schedule(5));

        let result = client
            .stream(&[], &[], recorder.clone(), &CancellationToken::new())
            .await;

        assert!(matches!(result, Err(LlmError::Http { status: 400, .. })));
        assert!(recorder.events().is_empty());
    }

    /// An empty strategy disables retries without hiding the transient error.
    #[tokio::test]
    async fn zero_retries_fails_on_the_first_transient_error() {
        let recorder = RetryRecorder::default();
        let client = LlmClient::new_flaky_mock(1, retryable_error(), "must not retry")
            .with_retry_schedule(fast_retry_schedule(0));

        let result = client
            .stream(&[], &[], recorder.clone(), &CancellationToken::new())
            .await;

        assert!(matches!(result, Err(LlmError::Stream(_))));
        assert!(recorder.events().is_empty());
    }

    #[tokio::test]
    async fn cancellation_during_the_wait_yields_an_empty_reply() {
        let cancel = CancellationToken::new();
        let recorder = RetryRecorder::cancelling(cancel.clone());
        let policy: StdSchedule = StdSchedule::from_millis(3_600_000);
        let client = LlmClient::new_flaky_mock(u32::MAX, retryable_error(), "must not retry")
            .with_retry_schedule(policy);

        let reply = client
            .stream(&[], &[], recorder, &cancel)
            .await
            .expect("cancellation is not an error");

        assert_eq!(reply.message().content.as_deref(), Some(""));
        assert!(reply.usage().is_none());
    }
}
