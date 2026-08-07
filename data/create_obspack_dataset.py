"""Download and prepare ObsPack evaluation data."""

from carbonbench_common.config import load_config
from neural_transport.datasets.obspack import (
    download_obspack,
    prepare_obspack_for_carboscope,
    set_freq,
)

if __name__ == "__main__":
    import argparse
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dir", type=str, default=str(load_config().storage.data_root))
    parser.add_argument("--freq", type=str, default="3h")
    parser.add_argument(
        "--obspack-url",
        "--obspack_url",
        dest="obspack_url",
        required=True,
        help="Temporary ObsPack archive URL obtained after submitting the download form",
    )
    args = parser.parse_args()

    set_freq(args.freq)

    download_obspack(args.save_dir, args.obspack_url)

    prepare_obspack_for_carboscope(
        args.save_dir,
    )
