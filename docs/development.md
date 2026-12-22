[Back to the README](../README.md)

# Development

```bash
pip install -e . --group test --group lint   # needs pip 25.1 or newer
pytest
ruff check . && ruff format --check .
```

CI runs the same checks on Linux (Python 3.9 with OpenCV 4.10, Python 3.12 and 3.15) and on
Windows, plus a build of the wheel.

The cover image is [`docs/images/cover.html`](images/cover.html) rendered with a headless
browser at 1280 x 640; its background is the output of
`face-wall 16 8 docs/images/cover-wall.jpg --seed 2026 --size 80`.

## How it works

```mermaid
flowchart LR
    A["Face folder<br/>.png .jpg .jpeg"] --> B["Read each image<br/>skip unreadable files"]
    B --> C{"--crop-faces?"}
    C -- yes --> D["YuNet finds the largest face,<br/>crop around it<br/>skip images without one"]
    C -- no --> E
    D --> E["Resize to one tile<br/>--size, default 72 x 72"]
    E --> F["Pick a random tile for every cell<br/>X columns x Y rows, --seed"]
    F --> G["Save the wall<br/>format from the file extension"]
```
