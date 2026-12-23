use thiserror::Error;

#[derive(Debug, Error)]
pub enum PreviewError {
    #[error("live interactive preview server is scheduled for M3 and not yet implemented in M0")]
    NotYetImplemented,
}

pub fn start_preview_stub() -> Result<(), PreviewError> {
    Err(PreviewError::NotYetImplemented)
}
