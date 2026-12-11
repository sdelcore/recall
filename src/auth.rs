use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fmt;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Capability {
    Search,
    Status,
    Ingest,
    Forget,
    Remember,
    Admin,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Principal {
    id: String,
    capabilities: HashSet<Capability>,
    collections: HashSet<String>,
    ingest_grants: HashSet<(String, String)>,
}

impl Principal {
    pub fn new(
        id: impl Into<String>,
        capabilities: impl IntoIterator<Item = Capability>,
        collections: impl IntoIterator<Item = String>,
    ) -> Self {
        Self::new_with_ingest_grants(id, capabilities, collections, std::iter::empty())
    }

    pub fn new_with_ingest_grants(
        id: impl Into<String>,
        capabilities: impl IntoIterator<Item = Capability>,
        collections: impl IntoIterator<Item = String>,
        ingest_grants: impl IntoIterator<Item = (String, String)>,
    ) -> Self {
        Self {
            id: id.into(),
            capabilities: capabilities.into_iter().collect(),
            collections: collections.into_iter().collect(),
            ingest_grants: ingest_grants.into_iter().collect(),
        }
    }

    pub fn permits_ingest(&self, namespace: &str, source_id: &str, collection: &str) -> bool {
        self.allows(Capability::Ingest)
            && self.permits_collection(collection)
            && self
                .ingest_grants
                .contains(&(namespace.to_owned(), source_id.to_owned()))
    }
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn allows(&self, capability: Capability) -> bool {
        self.capabilities.contains(&capability)
    }

    pub fn permits_collection(&self, collection: &str) -> bool {
        self.collections.contains(collection)
    }

    pub fn can_access_collection(&self, collection: &str) -> bool {
        self.permits_collection(collection)
    }

    pub fn status_scope<'a>(
        &self,
        collections: &'a [CollectionStatus],
    ) -> Result<ScopedStatus<'a>, AuthError> {
        if !self.allows(Capability::Status) {
            return Err(AuthError::Forbidden);
        }
        let visible: Vec<_> = collections
            .iter()
            .filter(|collection| self.permits_collection(&collection.name))
            .collect();
        let file_count = visible.iter().map(|collection| collection.file_count).sum();
        let chunk_count = visible
            .iter()
            .map(|collection| collection.chunk_count)
            .sum();
        Ok(ScopedStatus {
            collections: visible,
            file_count,
            chunk_count,
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CollectionStatus {
    pub name: String,
    pub file_count: usize,
    pub chunk_count: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScopedStatus<'a> {
    pub collections: Vec<&'a CollectionStatus>,
    pub file_count: usize,
    pub chunk_count: usize,
}

impl Principal {
    pub fn filter_collections<'a>(
        &self,
        requested: impl IntoIterator<Item = &'a str>,
    ) -> Vec<&'a str> {
        requested
            .into_iter()
            .filter(|collection| self.permits_collection(collection))
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct Credential {
    principal: Principal,
    digest: [u8; 32],
    revoked: bool,
}

impl Credential {
    pub fn issue(token: &str, principal: Principal) -> Result<Self, AuthError> {
        if token.is_empty() || token.bytes().any(|b| b.is_ascii_whitespace()) {
            return Err(AuthError::MalformedCredential);
        }
        Ok(Self {
            principal,
            digest: Sha256::digest(token.as_bytes()).into(),
            revoked: false,
        })
    }

    pub fn revoke(&mut self) {
        self.revoked = true;
    }

    pub fn authenticate(&self, authorization: Option<&str>) -> Result<&Principal, AuthError> {
        if self.revoked {
            return Err(AuthError::Unauthorized);
        }
        let token = parse_bearer(authorization.ok_or(AuthError::Unauthorized)?)?;
        let candidate: [u8; 32] = Sha256::digest(token.as_bytes()).into();
        if constant_time_eq(&candidate, &self.digest) {
            Ok(&self.principal)
        } else {
            Err(AuthError::Unauthorized)
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AuthError {
    MalformedCredential,
    Unauthorized,
    Forbidden,
    OriginDenied,
}

impl fmt::Display for AuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::MalformedCredential => "malformed credential",
            Self::Unauthorized => "unauthorized",
            Self::Forbidden => "forbidden",
            Self::OriginDenied => "origin denied",
        })
    }
}

impl std::error::Error for AuthError {}

pub fn parse_bearer(header: &str) -> Result<&str, AuthError> {
    let (scheme, token) = header.split_once(' ').ok_or(AuthError::Unauthorized)?;
    if !scheme.eq_ignore_ascii_case("bearer")
        || token.is_empty()
        || token.contains(' ')
        || token.bytes().any(|byte| byte.is_ascii_whitespace())
    {
        return Err(AuthError::Unauthorized);
    }
    Ok(token)
}

pub fn check_origin(origin: Option<&str>, allowed: &[String]) -> Result<(), AuthError> {
    match origin {
        None => Ok(()),
        Some(origin) if allowed.iter().any(|allowed| allowed == origin) => Ok(()),
        Some(_) => Err(AuthError::OriginDenied),
    }
}

fn constant_time_eq(left: &[u8; 32], right: &[u8; 32]) -> bool {
    left.iter()
        .zip(right)
        .fold(0u8, |diff, (a, b)| diff | (a ^ b))
        == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn principal() -> Principal {
        Principal::new(
            "client-1",
            [Capability::Search, Capability::Status],
            ["alpha".to_string()],
        )
    }

    #[test]
    fn capability_and_collection_grants_deny_by_default() {
        let principal = Principal::new("client-1", [Capability::Search], ["alpha".to_string()]);
        assert!(principal.allows(Capability::Search));
        assert!(!principal.allows(Capability::Status));
        assert_eq!(principal.filter_collections(["alpha", "beta"]), ["alpha"]);
    }

    #[test]
    fn status_requires_capability_and_scopes_names_and_counts() {
        let rows = vec![
            CollectionStatus {
                name: "alpha".into(),
                file_count: 2,
                chunk_count: 4,
            },
            CollectionStatus {
                name: "private".into(),
                file_count: 90,
                chunk_count: 900,
            },
        ];
        let scoped = principal().status_scope(&rows).unwrap();
        assert_eq!((scoped.file_count, scoped.chunk_count), (2, 4));
        assert_eq!(
            scoped
                .collections
                .iter()
                .map(|row| row.name.as_str())
                .collect::<Vec<_>>(),
            ["alpha"]
        );

        let no_grants = Principal::new("empty", [Capability::Status], Vec::<String>::new());
        let scoped = no_grants.status_scope(&rows).unwrap();
        assert!(scoped.collections.is_empty());
        assert_eq!((scoped.file_count, scoped.chunk_count), (0, 0));
        let no_status = Principal::new("search", [Capability::Search], ["alpha".into()]);
        assert_eq!(no_status.status_scope(&rows), Err(AuthError::Forbidden));
    }

    #[test]
    fn bearer_authentication_and_revocation() {
        let mut credential = Credential::issue("secret-token", principal()).unwrap();
        let principal = credential
            .authenticate(Some("Bearer secret-token"))
            .unwrap();
        assert_eq!(principal.id(), "client-1");
        assert_eq!(
            credential.authenticate(Some("Bearer wrong")),
            Err(AuthError::Unauthorized)
        );
        credential.revoke();
        assert_eq!(
            credential.authenticate(Some("Bearer secret-token")),
            Err(AuthError::Unauthorized)
        );
    }

    #[test]
    fn ingest_requires_capability_collection_and_exact_pair_grant() {
        let principal = Principal::new_with_ingest_grants(
            "ingest",
            [Capability::Ingest],
            ["notes".to_string()],
            [("ns".to_string(), "src".to_string())],
        );
        assert!(principal.permits_ingest("ns", "src", "notes"));
        assert!(!principal.permits_ingest("ns", "other", "notes"));
        assert!(!principal.permits_ingest("other", "src", "notes"));
        assert!(!principal.permits_ingest("ns", "src", "other"));
    }

    #[test]
    fn forget_capability_is_independent_of_search_and_ingest() {
        let forget_only = Principal::new("forget", [Capability::Forget], ["notes".to_string()]);
        assert!(forget_only.allows(Capability::Forget));
        assert!(!forget_only.allows(Capability::Search));
        assert!(!forget_only.allows(Capability::Ingest));

        let search_and_ingest = Principal::new(
            "existing",
            [Capability::Search, Capability::Ingest],
            ["notes".to_string()],
        );
        assert!(!search_and_ingest.allows(Capability::Forget));
    }

    #[test]
    fn remember_capability_is_independent_of_search_and_forget() {
        let remember_only =
            Principal::new("remember", [Capability::Remember], ["notes".to_string()]);
        assert!(remember_only.allows(Capability::Remember));
        assert!(!remember_only.allows(Capability::Search));
        assert!(!remember_only.allows(Capability::Forget));

        let search_and_forget = Principal::new(
            "existing",
            [Capability::Search, Capability::Forget],
            ["notes".to_string()],
        );
        assert!(!search_and_forget.allows(Capability::Remember));
    }

    #[test]
    fn absent_origin_is_allowed_and_supplied_origin_is_allowlisted() {
        let allowed = vec!["https://client.example".to_string()];
        assert!(check_origin(None, &allowed).is_ok());
        assert!(check_origin(Some(&allowed[0]), &allowed).is_ok());
        assert_eq!(
            check_origin(Some("https://evil.example"), &allowed),
            Err(AuthError::OriginDenied)
        );
    }
}
