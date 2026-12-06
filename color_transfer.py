"""Transfer the colors of a target image onto a source image with sliced OT.

Writes three files to the output folder: the transported image, an animation
of the transport (image and RGB histograms) and the SW^2 convergence curve.

Usage:
    python color_transfer.py SOURCE TARGET [--iterations N] [--seed S]
                             [--output-dir DIR]
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from PIL import Image, UnidentifiedImageError

from sliced_ot import (
    estimate_sw2,
    matched_target_projections,
    random_directions,
    sliced_transport_step,
)

# As in the report. On the sample images, the RMS gap between sorted
# projections drops below one color level within 25 iterations.
DEFAULT_ITERATIONS = 100
DEFAULT_SEED = 0
DEFAULT_OUTPUT_DIR = Path("outputs")

RESULT_FILENAME = "result.png"
ANIMATION_FILENAME = "transport.gif"
SW2_PLOT_FILENAME = "sw2_convergence.png"

# SW^2 is estimated every SW2_EVERY iterations on SW2_DIRECTIONS directions
# (10, as in the report). Each estimate sorts the source once per direction.
SW2_EVERY = 5
SW2_DIRECTIONS = 10

# Animation frames are downscaled: the GIF shows the image at a few hundred
# pixels, and keeping every full-resolution frame would cost ~4 MB each.
# Histograms are always computed at full resolution.
PREVIEW_MAX_SIDE = 400
ANIMATION_FIGSIZE = (10, 4)  # inches
ANIMATION_DPI = 80
ANIMATION_FPS = 10

N_COLOR_LEVELS = 256
CHANNEL_COLORS = ("red", "green", "blue")

logger = logging.getLogger(__name__)


@dataclass
class TransferRun:
    """What one color transfer run records.

    Attributes:
        result: Final transported image, full resolution, uint8 (H, W, 3).
        preview_frames: Downscaled image before transport and after each
            iteration, uint8.
        histograms: Per-channel color counts matching each preview frame,
            shape (3, 256) each.
        sw2_iterations: Iterations at which SW^2 was estimated.
        sw2_values: Estimated SW^2 at those iterations.
    """

    result: np.ndarray
    preview_frames: list[np.ndarray]
    histograms: list[np.ndarray]
    sw2_iterations: list[int]
    sw2_values: list[float]


def load_image(path: Path) -> np.ndarray:
    """Load an image as RGB values in [0, 255].

    Grayscale, palette and RGBA images are converted to RGB (alpha dropped).

    Args:
        path: Image file.

    Returns:
        Float array of shape (H, W, 3).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not an image Pillow can read.
    """
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    try:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.float64)
    except UnidentifiedImageError as error:
        raise ValueError(f"not a readable image file: {path}") from error


def to_uint8_image(points: np.ndarray, image_shape: tuple[int, ...]) -> np.ndarray:
    """Turn an (H*W, 3) color cloud back into an (H, W, 3) uint8 image.

    Values are rounded rather than truncated, so 254.9 becomes 255.
    """
    return np.rint(points).astype(np.uint8).reshape(image_shape)


def downscale(image: np.ndarray, max_side: int) -> np.ndarray:
    """Shrink an image so that its longest side is at most max_side pixels."""
    preview = Image.fromarray(image)
    preview.thumbnail((max_side, max_side))
    return np.asarray(preview)


def channel_histograms(image: np.ndarray) -> np.ndarray:
    """Count the pixels of each color level, per channel.

    Args:
        image: uint8 image (H, W, 3).

    Returns:
        Counts of shape (3, 256).
    """
    return np.stack(
        [
            np.bincount(image[..., channel].ravel(), minlength=N_COLOR_LEVELS)
            for channel in range(3)
        ]
    )


def run_color_transfer(
    source_image: np.ndarray, target_image: np.ndarray, n_iterations: int, seed: int
) -> TransferRun:
    """Advect the source colors toward the target colors, one slice at a time.

    Args:
        source_image: Source image, float (H, W, 3).
        target_image: Target image, float (H', W', 3); its size may differ.
        n_iterations: Number of slices (transport steps).
        seed: Seed of the random directions.

    Returns:
        The final image and what was recorded along the way.
    """
    source = source_image.reshape(-1, 3)
    target = target_image.reshape(-1, 3)

    # Independent streams: the transport must not depend on whether or how
    # often SW^2 is estimated.
    transport_seed, sw2_seed = np.random.SeedSequence(seed).spawn(2)
    transport_rng = np.random.default_rng(transport_seed)

    # SW^2 is always estimated on the same directions, so the curve shows the
    # transport rather than the Monte Carlo noise of the estimator. The target
    # side of the estimate then never changes and is computed once.
    sw2_directions = random_directions(
        SW2_DIRECTIONS, source.shape[1], np.random.default_rng(sw2_seed)
    )
    sw2_target = matched_target_projections(target, sw2_directions, source.shape[0])

    current = source
    image = to_uint8_image(current, source_image.shape)
    preview_frames = [downscale(image, PREVIEW_MAX_SIDE)]
    histograms = [channel_histograms(image)]
    sw2_iterations = [0]
    sw2_values = [estimate_sw2(current, sw2_directions, sw2_target)]
    logger.info("Iteration %d/%d  SW2 = %.4g", 0, n_iterations, sw2_values[-1])

    for iteration in range(1, n_iterations + 1):
        current = sliced_transport_step(current, target, transport_rng)
        image = to_uint8_image(current, source_image.shape)
        preview_frames.append(downscale(image, PREVIEW_MAX_SIDE))
        histograms.append(channel_histograms(image))

        if iteration % SW2_EVERY == 0 or iteration == n_iterations:
            sw2_iterations.append(iteration)
            sw2_values.append(estimate_sw2(current, sw2_directions, sw2_target))
            logger.info(
                "Iteration %d/%d  SW2 = %.4g", iteration, n_iterations, sw2_values[-1]
            )

    return TransferRun(image, preview_frames, histograms, sw2_iterations, sw2_values)


def save_animation(
    preview_frames: list[np.ndarray],
    histograms: list[np.ndarray],
    target_histogram: np.ndarray,
    path: Path,
) -> None:
    """Save a GIF of the transported image next to its RGB histograms.

    The target histograms are drawn dashed, to show where the transport goes.
    """
    fig, (ax_image, ax_hist) = plt.subplots(1, 2, figsize=ANIMATION_FIGSIZE)

    image_artist = ax_image.imshow(preview_frames[0])
    ax_image.axis("off")

    levels = np.arange(N_COLOR_LEVELS)
    for counts, color in zip(target_histogram, CHANNEL_COLORS, strict=True):
        ax_hist.plot(levels, counts, color=color, linestyle="--", alpha=0.5)
    hist_lines = [
        ax_hist.plot(levels, counts, color=color, label=color)[0]
        for counts, color in zip(histograms[0], CHANNEL_COLORS, strict=True)
    ]
    # Scaled on the source and target only: during the first iterations,
    # clipping briefly piles pixels at 0 or 255, and a scale fitted to that
    # transient peak would flatten every other frame.
    y_max = max(histograms[0].max(), target_histogram.max())
    ax_hist.set(
        xlim=(0, N_COLOR_LEVELS - 1),
        ylim=(0, 1.1 * y_max),
        xlabel="Intensity",
        ylabel="Pixel count",
        title="RGB histograms (dashed: target)",
    )
    ax_hist.legend()
    ax_hist.grid(True, alpha=0.3)
    fig.tight_layout()

    def update(frame_index: int) -> None:
        image_artist.set_data(preview_frames[frame_index])
        ax_image.set_title(f"Iteration {frame_index}/{len(preview_frames) - 1}")
        for line, counts in zip(hist_lines, histograms[frame_index], strict=True):
            line.set_ydata(counts)

    animation = FuncAnimation(fig, update, frames=len(preview_frames))
    animation.save(path, writer=PillowWriter(fps=ANIMATION_FPS), dpi=ANIMATION_DPI)
    plt.close(fig)


def save_sw2_plot(iterations: list[int], values: list[float], path: Path) -> None:
    """Save the SW^2 convergence curve, with a log scale to show its tail."""
    fig, ax = plt.subplots()
    ax.plot(iterations, values, marker="o")
    ax.set_yscale("log")
    ax.set(
        xlabel="Iteration",
        ylabel=r"$\mathrm{SW}^2(\mu_t, \nu)$",
        title="Convergence of sliced optimal transport",
    )
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def positive_int(text: str) -> int:
    """Argparse type for a strictly positive integer."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """Parse the command line; the parser is returned to report input errors."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="image whose colors are changed")
    parser.add_argument("target", type=Path, help="image providing the colors")
    parser.add_argument(
        "--iterations",
        type=positive_int,
        default=DEFAULT_ITERATIONS,
        help=f"number of slices (default: {DEFAULT_ITERATIONS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"seed of the random directions (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"folder for the results (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser, parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser, args = parse_args()

    try:
        source_image = load_image(args.source)
        target_image = load_image(args.target)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    logger.info(
        "Source %dx%d, target %dx%d pixels",
        source_image.shape[1],
        source_image.shape[0],
        target_image.shape[1],
        target_image.shape[0],
    )
    run = run_color_transfer(source_image, target_image, args.iterations, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(run.result).save(args.output_dir / RESULT_FILENAME)
    save_sw2_plot(
        run.sw2_iterations, run.sw2_values, args.output_dir / SW2_PLOT_FILENAME
    )
    logger.info("Rendering the animation (%d frames)", len(run.preview_frames))
    save_animation(
        run.preview_frames,
        run.histograms,
        channel_histograms(target_image.astype(np.uint8)),
        args.output_dir / ANIMATION_FILENAME,
    )
    logger.info("Results written to %s", args.output_dir)


if __name__ == "__main__":
    main()
