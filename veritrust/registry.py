"""
Platform Adapter Registry for VeriTrust AI.
Maps detected e-commerce platform names to their extraction adapters with a generic fallback.
"""


class PlatformAdapterRegistry:
    """Registry mapping platform identifiers to review extraction callables."""

    def __init__(self, default_adapter=None):
        self._adapters = {}
        self._default_adapter = default_adapter

    def register(self, platform_name, adapter_fn):
        """Registers an extraction callable for a platform name (case-insensitive key)."""
        if not platform_name or not callable(adapter_fn):
            raise ValueError("platform_name must be non-empty and adapter_fn must be callable.")
        self._adapters[platform_name.strip().lower()] = adapter_fn

    def set_default(self, adapter_fn):
        """Sets the fallback adapter used when no platform-specific adapter is registered."""
        if not callable(adapter_fn):
            raise ValueError("adapter_fn must be callable.")
        self._default_adapter = adapter_fn

    def get_adapter(self, platform_name):
        """Returns the registered adapter for platform_name, or the default fallback adapter."""
        key = (platform_name or "").strip().lower()
        return self._adapters.get(key, self._default_adapter)

    def list_platforms(self):
        """Returns sorted list of registered platform keys."""
        return sorted(self._adapters.keys())

    def extract(self, platform_name, url):
        """Dispatches URL extraction to the matching adapter."""
        adapter = self.get_adapter(platform_name)
        if not adapter:
            return [], f"No extraction adapter registered for {platform_name}."
        return adapter(url)
