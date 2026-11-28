"""Custom errors. The API turns these into clean HTTP responses."""


class IngestionError(Exception):
    """Something went wrong while reading a document. The message is safe to show to users."""


class FileValidationError(IngestionError):
    """The uploaded file was rejected (wrong type, too large, empty...)."""


class DuplicateDocumentError(IngestionError):
    """The same file content was uploaded before."""

    def __init__(self, existing_id: int):
        super().__init__(f"This file has already been uploaded (document id {existing_id}).")
        self.existing_id = existing_id


class IndexingError(Exception):
    """A document could not be added to the vector index. The message is safe to show."""


class NotIndexableError(IndexingError):
    """The document is not in a state that can be indexed (for example it failed extraction)."""


class EmbeddingMismatchError(IndexingError):
    """The index was built with a different embedding model than the one configured now."""


class LLMUnavailableError(Exception):
    """The local language model could not answer. The message is safe to show."""