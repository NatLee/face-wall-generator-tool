<p align="center">
  <img src="docs/images/cover.png" alt="face-wall: a grid of faces next to the text 'Tile faces into a grid. Test your face detector.'" width="100%">
</p>

# Face Wall Generator Tool

[![CI](https://github.com/NatLee/face-wall-generator-tool/actions/workflows/ci.yml/badge.svg)](https://github.com/NatLee/face-wall-generator-tool/actions/workflows/ci.yml)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)
![OpenCV 4.10+](https://img.shields.io/badge/OpenCV-4.10%2B-5c3ee8)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Need a test image with lots of faces in it? `face-wall` takes a folder of face pictures and tiles
them into an X-by-Y grid, picking a face at random for every cell. You get one image with a known
number of faces at known positions, which is exactly what you want when you check a face detection
or recognition model: run the model, compare what it found with the grid. If your pictures are
ordinary photos rather than face crops, `--crop-faces` cuts each one down to the face first, using
the small YuNet detector that runs inside OpenCV.

![An 8 x 4 face wall made from the sample faces](docs/images/sample-wall.jpg)

<sub>`face-wall 8 4 docs/images/sample-wall.jpg --seed 1 --size 96`, made from the sample faces
in [`faces/`](faces/). They are public-domain NASA portraits and paintings; see
[CREDITS.md](CREDITS.md).</sub>

## Quick start

You need Python 3.9 or newer.

```bash
pip install git+https://github.com/NatLee/face-wall-generator-tool
```

Put some face images (`.png`, `.jpg` or `.jpeg`) in a folder called `faces/` and run:

```bash
face-wall 8 6                                        # 8 columns by 6 rows, saved as wall.jpg
face-wall 8 6 walls.png --seed 42                    # the same wall every time
face-wall 6 2 out.jpg --faces photos --crop-faces    # ordinary photos, cropped to the face
```

Or from Python:

```python
from face_wall import generate_face_wall

generate_face_wall(8, 6, "wall.jpg", faces="faces", seed=42)
```

## From photo to tile

With `--crop-faces`, the photos on the left become the tiles on the right:

<table>
  <tr>
    <td width="44%"><img src="docs/images/portraits-input.jpg" alt="Four uncropped portraits: a painting, a full-length photo, a woodblock print and a studio portrait" width="100%"></td>
    <td width="56%"><img src="docs/images/crop-wall.jpg" alt="The same four pictures, each cropped to the face" width="100%"></td>
  </tr>
</table>

## Documentation

| Page | What's in it |
|---|---|
| [Usage](docs/usage.md) | Installing from a clone, all options, more examples, the Python API |
| [Development](docs/development.md) | How it works, running the tests |

## Sample images and credits

The faces in [`faces/`](faces/) and the photos in [`examples/portraits/`](examples/portraits/) are
public-domain images from Wikimedia Commons: official NASA astronaut portraits plus a few old
paintings and prints. [CREDITS.md](CREDITS.md) lists the source, author and licence of each one,
and the licence of the YuNet model.

The people in the photos still have personality rights, so use them as test data, not in adverts.

## License

MIT, see [LICENSE](LICENSE). The sample images are public domain and the bundled YuNet model is
MIT-licensed; details in [CREDITS.md](CREDITS.md).
