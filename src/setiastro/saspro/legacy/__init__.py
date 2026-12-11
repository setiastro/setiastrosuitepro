# Lazy: importing a submodule such as legacy.numba_utils must not drag in
# image_manager (and with it Qt). The names below load on first access.
__all__ = ["ImageManager", "load_image", "save_image"]


def __getattr__(name):
    if name in __all__:
        from . import image_manager
        return getattr(image_manager, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
