"""Compose archived panels into captioned demonstrations. No model dependencies."""

import argparse, subprocess, io
from pathlib import Path
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont, ImageOps
from graphics import A, DARK, save

FF = imageio_ffmpeg.get_ffmpeg_exe()
FONT = Path("/System/Library/Fonts/Supplemental")
ACC = "#73E2C7"


def label(im, x, y, s, size=32, color="white", bold=False):
    font = ImageFont.truetype(
        str(FONT / ("Arial Bold.ttf" if bold else "Arial.ttf")), size
    )
    assert font.getlength(s) + x <= im.width, (s, font.getlength(s))
    ImageDraw.Draw(im).text((x, y), s, font=font, fill=color, anchor="lt")


def panel(file, x=0, y=0, w=None, h=None):
    args = ["-vf", f"crop={w}:{h or w}:{x}:{y}:exact=1"] if w else []
    return Image.open(
        io.BytesIO(
            subprocess.check_output(
                [
                    FF,
                    "-loglevel",
                    "error",
                    "-i",
                    str(file),
                    *args,
                    "-frames:v",
                    "1",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "-",
                ]
            )
        )
    ).convert("RGB")


def fit(im, size):
    return ImageOps.contain(im, size, Image.Resampling.LANCZOS)


def plate(path, panels, labels, heading, footer):
    n = len(panels)
    side = 444
    im = Image.new("RGB", (n * (side + 12) + 52, side + 184), DARK)
    label(im, 32, 28, heading, 29, ACC, True)
    for i, (p, title) in enumerate(zip(panels, labels)):
        x = 32 + (side + 12) * i
        im.paste(fit(p, (side, side)), (x, 84))
        label(im, x, side + 102, title, 26, "white", True)
    label(im, 32, side + 146, footer, 22, "#C6D9E5")
    publish(im, path)


def publish(im, path):
    target = A / path
    target.parent.mkdir(parents=True, exist_ok=True)
    im.save(target, quality=91, optimize=True)


def gif(path, frames, width=800):
    path.parent.mkdir(parents=True, exist_ok=True)
    seq = [fit(im, (width, 1000)).quantize(256, dither=0) for im in frames]
    seq[0].save(
        path, save_all=True, append_images=seq[1:], duration=1900, loop=0, disposal=2
    )


def private(out, dest):
    if A.parents[1] in dest.resolve().parents or dest.resolve() == A.parents[1]:
        raise ValueError("Keep restricted galleries outside the checkout")
    rgb = (
        out
        / "phase16a17_error_decomposition_20261208_final/visualizations/yolo_vs_dino_holdout1200.jpg"
    )
    ir = (
        out
        / "mr23_joint_dino_unet_fcos/visualizations/06_qualitative_boxes_masks_success_failure.png"
    )
    for tag, pics in [
        (
            "rgb",
            [
                panel(rgb, 10 + i % 2 * 580, 30 + i // 2 * 355, 560, 315)
                for i in range(4)
            ],
        ),
        ("thermal", [panel(ir, 0, y, 2250, 475) for y in (95, 623, 1151)]),
    ]:
        frames = []
        for i, p in enumerate(pics):
            im = Image.new("RGB", (p.width, p.height + 62), DARK)
            label(
                im,
                14,
                15,
                "Local review only   /   "
                + (
                    ["Both", "YOLO only", "DINO only", "Missed by both"][i]
                    if tag == "rgb"
                    else "Thermal comparison " + str(i + 1)
                ),
                23,
            )
            im.paste(p, (0, 62))
            frames.append(im)
        gif(dest / (tag + ".gif"), frames, 1600)


def card(tag, title, note, pics):
    im = Image.new("RGB", (1280, 720), DARK)
    label(im, 54, 38, "LOGXY     /     " + tag.upper(), 25, ACC, True)
    label(im, 54, 92, title, 44, "white", True)
    w = 1180 // len(pics)
    for j, p in enumerate(pics):
        pic = fit(p, (w - 12, 426))
        im.paste(pic, (50 + w * j + (w - pic.width) // 2, 377 - pic.height // 2))
    label(im, 54, 631, note, 29)
    return im


def movie(slides):
    path = A / "video_previews/overview.mp4"
    publish(slides[0], "video_previews/overview.png")
    proc = subprocess.Popen(
        [
            FF,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x720",
            "-r",
            "10",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    for i, slide in enumerate(slides):
        for j in range(45):
            frame = slide.copy()
            ImageDraw.Draw(frame).rectangle(
                (0, 708, 1280 * (45 * i + j + 1) // (45 * len(slides)), 720), fill=ACC
            )
            proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("video encoding failed")


def main(root):
    out = root / "outputs"
    rgb = [
        panel(root / f"data/aos/raw_lowres/RAW_lowresRGB/O3/RGB_rect/DSC{i:05d}.JPG")
        for i in (4234, 4239, 4244)
    ]
    raw, integral = [
        panel(
            out
            / "mr18c_aos_pose_correction/reconstructed_images"
            / variant
            / "TRAIN_O3_00_20200122_145952.png"
        )
        for variant in ("R0_single_view", "P_glv_N16_R35_mm")
    ]
    ref, visible, consensus, refined = [
        panel(
            out
            / "mr28_multiview_multimodal/visualizations/01_mr25_vs_mr28_visual_overlays_and_rgb_integral.png",
            x,
            610,
            455,
        )
        for x in (41, 555, 1070, 1584)
    ]
    geo = [
        panel(
            out
            / "mr25_geometric_multiview_detection/visualizations/07_qualitative_multiview_projection_and_fusion.png",
            x,
            86,
            661,
        )
        for x in (39, 753, 1466, 2179)
    ]
    seq, sync = [
        panel(
            out
            / "mr30_aos_drone_swarm_simulation/visualizations/02_sequential_vs_synchronized_and_ghosts.png",
            1043,
            y,
            660,
        )
        for y in (177, 891)
    ]
    plate(
        "hero/canopy.jpg",
        [rgb[0], geo[0], refined],
        [
            "RGB   /   Canopy · O3",
            "Thermal   /   Single view · O2",
            "Fusion   /   RGB refinement · O3",
        ],
        "LOGXY     /     AERIAL FOREST SEARCH                                      VISIBLE     +     INFRARED",
        "AOS   /   Separate examples from Schedl, Kurmi & Bimber  ·  CC BY 4.0     /     LogXY predictions and registration",
    )
    plate(
        "aos/observations.jpg",
        [ref, raw, integral, consensus],
        [
            "Registered RGB",
            "Thermal reference",
            "Thermal integral",
            "Thermal consensus",
        ],
        "AOS     /     O3     +     REFERENCE 00",
        "Green   /   annotations      Red   /   projected detections      Integral   /   LogXY reconstruction, separate from box fusion",
    )
    plate(
        "fusion/boxes.jpg",
        [visible, consensus, refined],
        ["RGB integral · LoRA", "Thermal consensus", "After RGB refinement"],
        "AOS     /     O3     +     COORDINATE REFINEMENT",
        "Green   /   reference     Cyan   /   RGB     Red   /   thermal     Gold   /   post-consensus refinement",
    )
    plate(
        "simulation/ghosts.jpg",
        [seq, sync],
        ["Sequential", "Synchronized"],
        "SIMULATION     /     MOTION AT 1.2 m/s",
        "One paired world   /   Green references · dashed predictions",
    )

    def chart(name):
        return Image.open(A / (name + ".png")).convert("RGB")

    def group(name, tag, items):
        frames = [card(tag, t, c, p) for t, c, p in items]
        gif(A / f"animations/{name}.gif", frames)
        return frames

    r = group(
        "rgb",
        "ForestPersons   /   holdout · aggregate",
        [
            (
                "Which detector finds more people?",
                "YOLO11s leads at IoU 0.50. LoRA FCOS supplies RGB evidence for fusion.",
                [chart("rgb/detectors")],
            ),
            (
                "Visibility changes the result",
                "At 20% visibility even YOLO11s misses more than one person in five.",
                [chart("rgb/visibility")],
            ),
            (
                "Pose is a second source of variation",
                "The test groups differ in size and visibility. These are descriptive slices.",
                [chart("rgb/pose")],
            ),
        ],
    )
    t = group(
        "thermal",
        "ForestPersonsIR   /   validation · aggregate",
        [
            (
                "Boxes or probability maps?",
                "LoRA FCOS is the standalone choice. Frozen FCOS produces fewer false alarms.",
                [chart("thermal/detectors")],
            ),
            (
                "Check the overlap criterion",
                "Both 3,000-image FCOS models recover 599 of 600 at either overlap threshold.",
                [chart("thermal/overlap")],
            ),
            (
                "Keep the dense map for multi-view work",
                "Pseudo masks support the geometric branch. Direct FCOS predicts boxes.",
                [chart("architecture/thermal")],
            ),
        ],
    )
    a = group(
        "reveal",
        "AOS   /   O3 · Schedl, Kurmi & Bimber · CC BY 4.0",
        [
            (
                "Can a different viewpoint reveal a person?",
                "Branches obscure different parts of the scene as the camera moves.",
                rgb,
            ),
            (
                "One thermal view and a 16-view integral",
                "LogXY aligns and integrates observations through gaps in the canopy.",
                [raw, integral],
            ),
            (
                "A separate path combines detections",
                "Green boxes mark people. Red boxes show projected thermal consensus.",
                [raw, consensus],
            ),
        ],
    )
    g = group(
        "geometry",
        "AOS   /   O2 · Schedl, Kurmi & Bimber · CC BY 4.0",
        [
            (
                title,
                "Archived thermal detections on one reference plane. Green marks annotations.",
                [geo[0], p],
            )
            for title, p in zip(
                [
                    "Single view and independent observations",
                    "Project boxes into a common frame",
                    "Combine support across views",
                ],
                geo[1:],
            )
        ],
    )
    f = group(
        "fusion",
        "AOS   /   O3 · Schedl, Kurmi & Bimber · CC BY 4.0",
        [
            (
                "Register the two sensors",
                "Warp the RGB view into thermal coordinates before comparing boxes.",
                [ref, raw],
            ),
            (
                "Two sources of evidence",
                "RGB integral predictions in cyan and thermal consensus in red.",
                [visible, consensus],
            ),
            (
                "An archived refinement example",
                "Gold shows RGB refinement after consensus. The localization profile reverses the order.",
                [consensus, refined],
            ),
        ],
    )
    m = group(
        "swarm",
        "Synthetic   /   moving people · 1.2 m/s",
        [
            (
                "A long sweep mixes different instants",
                "Sequential thermal fusion finds 3 of 18 targets across six simulated worlds.",
                [seq],
            ),
            (
                "Freeze acquisition time across views",
                "Synchronized thermal fusion finds 13 of 18. The two panels show one paired world.",
                [seq, sync],
            ),
            (
                "Compare the same six simulated worlds",
                "Weighted boxes recover 14 of 18. Physical swarm performance remains unknown.",
                [chart("simulation/synchronization")],
            ),
        ],
    )
    movie(
        [
            a[0],
            r[0],
            r[1],
            card(
                "ForestBelongings",
                "A person alert may overlap clothing",
                "These overlaps need review. The item labels cannot confirm false alarms.",
                [chart("benchmarks/belongings")],
            ),
            *t,
            a[1],
            g[-1],
            f[1],
            f[2],
            card(
                "AOS   /   six scenes",
                "Choose recall or tighter localization",
                "Rescue favors recall. Refining first improves AP50 and exceeds the false-alarm budget.",
                [chart("fusion/tradeoffs")],
            ),
            *m,
            card(
                "LogXY   /   observation states",
                "What remains unknown?",
                "Keep occlusion and unreliable geometry separate from an observed area with no alert.",
                [chart("architecture/routing")],
            ),
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--private-only", type=Path)
    args = parser.parse_args()
    if args.private_only:
        private(args.root / "outputs", args.private_only)
    else:
        main(args.root)
