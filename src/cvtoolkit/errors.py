"""Exceptions raised by the toolkit."""


class ToolkitError(Exception):
    """Base class, so callers can catch everything with one ``except``."""


class ImageReadError(ToolkitError):
    """The image file is missing, unreadable, too large or not an image."""


class ConfigError(ToolkitError):
    """A configuration value is unknown or outside its valid range."""
