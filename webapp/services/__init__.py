"""Services package for the Arma Reforger base map generation pipeline."""


def _allow_terrain_sized_images() -> None:
    """Let Pillow open a full-size raster of the largest terrain (#739).

    A 16384-face terrain has 16384x16384 surface masks and a 16385x16385
    heightmap: 268 M px, past Pillow's decompression-bomb error at twice its
    default MAX_IMAGE_PIXELS (179 M), so the raster check could not read the
    masks the pipeline had just written. The limit is raised to that size
    with a margin, not removed.
    """
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        return
    from config.terrain import MAX_TERRAIN_GRID_SIZE

    largest = (MAX_TERRAIN_GRID_SIZE + 1) ** 2
    # Pillow warns past MAX_IMAGE_PIXELS and errors past twice it.
    if Image.MAX_IMAGE_PIXELS is not None and Image.MAX_IMAGE_PIXELS < largest:
        Image.MAX_IMAGE_PIXELS = largest


_allow_terrain_sized_images()
