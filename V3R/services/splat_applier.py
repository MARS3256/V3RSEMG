"""Import Gaussian splats into Blender.

Blender >= 5.3 imports 3DGS PLY/SPZ natively; on older Blender (the add-on targets 5.2) this is a
fallback note: keep the point cloud and tell the user to upgrade. No worker or torch here.
"""

import bpy

SPLAT_NAME = "V3R_splats"
SPLAT_COLLECTION = "V3R Splats"


def blender_supports_splats() -> bool:
    """True when this Blender can import Gaussian splats natively (5.3+)."""
    return tuple(int(x) for x in str(bpy.app.version).split(".")[:3]) >= (5, 3, 0)


def _native_import(path: str) -> None:
    """Import a .ply/.splat with Blender's native 3DGS importer (Blender 5.3+)."""
    last_error: str | None = None
    for operator in ("import_mesh.splat", "import_mesh.gaussian_splat", "import_mesh.ply"):
        fn = getattr(bpy.ops.import_mesh, operator, None)
        if fn is None:
            continue
        try:
            fn(filepath=path)
            return
        except Exception as exc:  # wrong operator or bad file; try the next one
            last_error = exc
    raise RuntimeError(f"native Blender splat import failed: {last_error}")


def apply_splat(path: str, min_version: str = "5.3") -> str:
    """Import one .splat/.ply Gaussian-splat file; return a user-facing note."""
    major, minor, patch = (int(x) for x in min_version.split("."))
    if tuple(int(x) for x in str(bpy.app.version).split(".")[:3]) < (major, minor, patch):
        return (
            f"Gaussian splats need Blender {min_version}+ (this is {bpy.app.version}); "
            "showing the point cloud instead"
        )
    try:
        _native_import(path)
    except Exception as exc:
        raise RuntimeError(f"cannot import splats into Blender {bpy.app.version}: {exc}") from exc
    collection = bpy.data.collections.get(SPLAT_COLLECTION)
    if collection is None:
        collection = bpy.data.collections.new(SPLAT_COLLECTION)
        bpy.context.scene.collection.children.link(collection)
    return "Gaussian splats imported natively"
