# Sailing film

A one-minute, realistic film of a yacht racing through rough sea at sunset, made only with code: no camera, no stock footage, no AI video service.

```bash
pip install numpy scikit-image      # also needs g++ and ffmpeg
./render.sh out                     # -> out/film.mp4
W=640 H=360 ./render.sh draft       # quick draft
./render.sh out 2                   # only shot 2
```

It runs on the CPU. On 4 cores, 1280x720 takes 2 to 3 seconds per frame, over an hour in total. The result is scaled to 1920x1080. Finished shots are kept, so you can stop and continue.

| File | Does |
|---|---|
| `boat.py` | Builds the yacht and crew as triangles |
| `ocean.cpp` | Simulates waves, foam, spray and boat motion, and renders them with sky and clouds |
| `sound.py` | Synthesises wind, sea and bow impacts from the simulated motion |

Things to change in `ocean.cpp`: camera moves in `camera()`, shot lengths in `SHOT_LEN` (also in `render.sh` and `sound.py`), sun height in `SUN_EL` (delete `sky.bin` afterwards), wind strength in `U10`.

The waves use the JONSWAP spectrum and Tessendorf's FFT method.
