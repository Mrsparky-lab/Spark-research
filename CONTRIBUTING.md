# Known limits, and how you can help

Help is welcome: checks, corrections, or your own numbers.

## Known limits

- **We have two machines of one make** (ASUS Ascent GX10). We can't say how much other units differ.
- **Many results come from a single run or a small test.** Each page says which. Small gaps between scores can be luck.
- **The parts marked as drafts** are still being checked and may change.
- **Some tests can't be repeated by others.** Our app-building tasks stay private, so that no model gets trained on them.
- **One open question:** our BF16/FP16 speed is lower than one published result, and we don't know why. See [tensor cores](docs/tensor-cores.md).

More limits for the hardware tests are in the [README](README.md#limitations).

## Where we'd like help

- **Run our hardware tests on your DGX Spark or GB10.** They're in `bench/`, and a second opinion is worth a lot, including when it disagrees.
- **Tell us where we're wrong.** A bad method or a missed earlier result is good to know.
- **Repeat a result on other hardware or another model.**

## How to send it

- **Results, questions or mistakes:** [open an issue](https://github.com/Mrsparky-lab/Spark-research/issues/new/choose). Please include your machine, software versions, the command you ran and how many runs you did.
- **Fixes:** send a pull request. Small ones are easiest.
- **Please don't post** passwords, keys or private data.

This is a hobby project, so replies may take a few days. We do this with the assistance of Claude, which runs a lot of the experiments. Anything you send in is shared under the repo's MIT licence.
