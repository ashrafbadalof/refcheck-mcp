class SourceError(Exception):
    """A source could not be reached or answered with an error.

    This means "we could not check", which is different from "not found".
    """
