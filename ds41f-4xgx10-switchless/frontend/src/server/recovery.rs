//! Recover only the submitted prompt after an interrupted multimodal turn or tool.
//! CANCEL stops generation; RELEASE would destroy even the last prompt snapshot.
//! DONE counts sent samples, not speculative rows that the engine may have fed.

use super::{App, DoneReason, Duration, EngineEvent, Gen, ImageHistory};
use crate::protocol::Done;
use std::mem;
use std::sync::Arc;

fn confirmed(d: &Done, req: u64, prompt: usize, sent: usize) -> bool {
    // Even a queued cancellation echoes the full prompt length. Only a sample
    // proves that prefill completed. A normal terminal can race a disconnect.
    d.req_id == req && d.reason != DoneReason::Error && d.error.is_empty()
        && d.prompt_tokens as usize == prompt && d.cached_tokens < d.prompt_tokens
        && sent > 0 && d.completion_tokens as usize == sent
}

struct Checkpoint {
    app: Arc<App>,
    req: u64,
    session: u64,
    text: String,
    prompt: Vec<u32>,
    image: Option<ImageHistory>,
}

impl Checkpoint {
    fn finish(self, verified: bool) {
        let mut table = self.app.sessions.lock().unwrap();
        let releases = if verified {
            // The normal planner verifies IDs and image identities on the next
            // turn. It must never see an unconfirmed assistant/tool suffix.
            table.finish(self.session, &self.text, &self.prompt, &[], &self.app.tok, self.image.as_ref())
        } else {
            table.abandon(self.session);
            vec![self.session]
        };
        drop(table);
        for id in releases {
            self.app.engine.release(id);
        }
        eprintln!("req {} interrupted: session {} {} ({} prompt ids)", self.req, self.session,
            if verified { "indexed input only" } else { "released: unverified" }, self.prompt.len());
    }
}

impl Gen {
    fn checkpoint(&mut self) -> Checkpoint {
        Checkpoint {
            app: self.app.clone(), req: self.req_id, session: self.session_id,
            text: mem::take(&mut self.finish_text), prompt: mem::take(&mut self.prompt_ids),
            image: self.image_history.take(),
        }
    }

    pub(super) fn commit_input_only(&mut self, done: &Done) {
        let verified = confirmed(done, self.req_id, self.prompt_ids.len(), self.ids.len());
        self.checkpoint().finish(verified);
    }

    pub(super) fn cancel_to_prompt(&mut self) {
        // Register before CANCEL. The slot stays busy until the terminal event;
        // no response, parser, image payload, output or gate pass moves to this task.
        let runtime = tokio::runtime::Handle::try_current();
        let runtime = runtime.ok().filter(|_| self.app.sessions.lock().unwrap()
            .begin_cancel(self.session_id, mem::take(&mut self.prompt_text)));
        if !self.cancelled {
            self.app.engine.cancel(self.req_id);
        }
        let Some(runtime) = runtime else {
            self.abandon_session();
            return;
        };
        let mut rx = self.rx.take().unwrap();
        let mut sent = self.ids.len();
        let checkpoint = self.checkpoint();
        runtime.spawn(async move {
            let terminal = async {
                while let Some(event) = rx.recv().await {
                    match event {
                        EngineEvent::Tokens(t) if t.req_id == checkpoint.req => sent += t.ids.len(),
                        EngineEvent::Tokens(_) => return false,
                        EngineEvent::Done(d) => return confirmed(&d, checkpoint.req, checkpoint.prompt.len(), sent),
                    }
                }
                false
            };
            let verified = tokio::time::timeout(Duration::from_secs(3), terminal).await.unwrap_or(false);
            checkpoint.finish(verified);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_requires_evidence_of_completed_prefill() {
        let d = Done {
            req_id: 7, reason: DoneReason::Cancelled, prompt_tokens: 4096, cached_tokens: 4000,
            completion_tokens: 12, queue_us: 0, prefill_us: 0, decode_us: 0, error: String::new(),
        };
        let ok = |d: &Done| confirmed(d, 7, 4096, 12);
        for reason in [DoneReason::Cancelled, DoneReason::Stop, DoneReason::Length, DoneReason::Context] {
            assert!(ok(&Done { reason, ..d.clone() }));
        }
        assert!(!ok(&Done { reason: DoneReason::Error, ..d.clone() }));
        assert!(!ok(&Done { error: "failed".into(), ..d.clone() }));
        assert!(!ok(&Done { cached_tokens: 4097, ..d.clone() }));
        assert!(!confirmed(&d, 8, 4096, 12));
        assert!(!confirmed(&d, 7, 4097, 12));
        assert!(!confirmed(&d, 7, 4096, 11));
        assert!(!confirmed(&Done { completion_tokens: 0, ..d }, 7, 4096, 0));
    }
}
