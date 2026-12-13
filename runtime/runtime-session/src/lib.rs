//! `tensvode-runtime-session` — Multi-turn session anchor store with strict `IsolationDomainId`
//! binding, LRU capacity eviction, and operator-authorized public prefix warmup.

use std::collections::HashMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, TokenId};

/// Proof capability required before registering any prefix into `IsolationDomainId::authorized_public()` (domain `0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperatorPublicPrefixGrant {
    pub operator_key_id: u32,
    pub tail_zeroized_proven: bool,
}

#[derive(Clone, Debug)]
pub struct SessionState {
    pub session_id: String,
    pub domain: IsolationDomainId,
    pub committed_tokens: Vec<TokenId>,
    pub last_touch_tick: u64,
}

#[derive(Debug)]
pub struct SessionStore {
    max_sessions: usize,
    tick: u64,
    sessions: HashMap<String, SessionState>,
    warmed_public_prefixes: Vec<Vec<TokenId>>,
}

impl Default for SessionStore {
    fn default() -> Self {
        Self::with_capacity(4096)
    }
}

impl SessionStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_capacity(max_sessions: usize) -> Self {
        Self {
            max_sessions: max_sessions.max(1),
            tick: 1,
            sessions: HashMap::new(),
            warmed_public_prefixes: Vec::new(),
        }
    }

    /// Registers an immutable public system prompt ONLY with an `OperatorPublicPrefixGrant` proving tail-slot zeroization.
    pub fn warmup_authorized_public_prefix(
        &mut self,
        grant: OperatorPublicPrefixGrant,
        tokens: Vec<TokenId>,
    ) -> CoreResult<usize> {
        if tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "public prefix warmup tokens cannot be empty",
            ));
        }
        if !grant.tail_zeroized_proven {
            return Err(CoreError::Config(
                "public prefix tail slots must be zeroization-proven before shared warmup",
            ));
        }
        self.warmed_public_prefixes.push(tokens);
        Ok(self.warmed_public_prefixes.len())
    }

    #[must_use]
    pub fn public_prefixes(&self) -> &[Vec<TokenId>] {
        &self.warmed_public_prefixes
    }

    pub fn upsert_turn(
        &mut self,
        session_id: &str,
        domain: IsolationDomainId,
        appended_tokens: &[TokenId],
    ) -> CoreResult<usize> {
        if domain.is_public() {
            return Err(CoreError::Config(
                "tenant multi-turn sessions cannot bind to reserved authorized_public domain 0",
            ));
        }
        self.tick += 1;
        if let Some(existing) = self.sessions.get_mut(session_id) {
            if existing.domain != domain {
                return Err(CoreError::Config(
                    "cross-tenant IsolationDomainId mismatch on session resume",
                ));
            }
            existing.committed_tokens.extend_from_slice(appended_tokens);
            existing.last_touch_tick = self.tick;
            return Ok(existing.committed_tokens.len());
        }
        if self.sessions.len() >= self.max_sessions {
            if let Some(lru_key) = self
                .sessions
                .iter()
                .min_by_key(|(_, v)| v.last_touch_tick)
                .map(|(k, _)| k.clone())
            {
                self.sessions.remove(&lru_key);
            }
        }
        self.sessions.insert(
            session_id.to_string(),
            SessionState {
                session_id: session_id.to_string(),
                domain,
                committed_tokens: appended_tokens.to_vec(),
                last_touch_tick: self.tick,
            },
        );
        Ok(appended_tokens.len())
    }

    pub fn get_for_domain(
        &self,
        session_id: &str,
        domain: IsolationDomainId,
    ) -> CoreResult<Option<&SessionState>> {
        match self.sessions.get(session_id) {
            Some(s) if s.domain != domain => Err(CoreError::Config(
                "forbidden cross-tenant session read attempt",
            )),
            other => Ok(other),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn enforces_domain_isolation_public_warmup_grant_and_lru_capacity() {
        let mut store = SessionStore::with_capacity(2);
        assert!(
            store
                .warmup_authorized_public_prefix(
                    OperatorPublicPrefixGrant {
                        operator_key_id: 1,
                        tail_zeroized_proven: false
                    },
                    vec![TokenId(1)]
                )
                .is_err()
        );
        store
            .warmup_authorized_public_prefix(
                OperatorPublicPrefixGrant {
                    operator_key_id: 1,
                    tail_zeroized_proven: true,
                },
                vec![TokenId(1), TokenId(2)],
            )
            .unwrap();

        let d1 = IsolationDomainId::try_private(10).unwrap();
        let d2 = IsolationDomainId::try_private(20).unwrap();
        store.upsert_turn("s1", d1, &[TokenId(5)]).unwrap();
        store.upsert_turn("s2", d1, &[TokenId(6)]).unwrap();
        // Cross-tenant hijack of `s1` by `d2` MUST fail!
        assert!(store.upsert_turn("s1", d2, &[TokenId(7)]).is_err());
        assert!(store.get_for_domain("s1", d2).is_err());

        // Inserting `s3` evicts oldest (`s1`)
        store.upsert_turn("s3", d2, &[TokenId(8)]).unwrap();
        assert!(store.get_for_domain("s1", d1).unwrap().is_none());
    }
}
