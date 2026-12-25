# Forest film

A one-minute film of a misty autumn forest at sunrise, with a stream, sunbeams, falling leaves, birdsong and a fast flight between the trees. Made only with code and free tools. No account, key, stock footage or AI video service.

## Run it (Windows, Mac or Linux)

1. Install Python from [python.org](https://www.python.org/downloads/). On Windows, tick "Add Python to PATH".
2. Download this folder. You need `make_forest.py` and `forest.cpp` together.
3. Open a terminal in the folder and run:

```bash
pip install numpy ziglang imageio-ffmpeg
python make_forest.py --quality draft
```

The film appears in the `out` folder. The draft is small and blurry on purpose: it only checks that everything works. Then make the real one:

```bash
python make_forest.py                   # full HD, 1920x1080
python make_forest.py --quality best    # full HD, cleanest, about twice as slow
python make_forest.py --vertical        # for Shorts and Reels
```

You can stop with Ctrl+C and run the same command to continue. Finished shots are kept. The program shows the time left. It uses the processor, not the graphics card, so more cores means faster.

## Change it

In `forest.cpp`: camera moves in `camera()`, sun direction and colour in `SUN` and `SUNC`, mist in `fogD()`, leaf colours in `albedoOf()`. Shot lengths are in `LEN`, and also in `SHOTS` in `make_forest.py`. After a change to `forest.cpp`, the next run renders every shot again.
