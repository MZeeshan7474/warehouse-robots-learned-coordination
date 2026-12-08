"""Watch one method, or both side by side, and optionally save a GIF or MP4.

Examples
--------
    python run_demo.py --method hybrid --robots 24 --live
    python run_demo.py --method compare --robots 32 --live
    python run_demo.py --method compare --robots 32 --gif media/compare_32.gif
    python run_demo.py --method compare --robots 32 --mp4 media/compare_32.mp4

The live window uses tkinter, which comes with Python. MP4 export needs ffmpeg
on the PATH.
"""
import argparse

from warehouse.render import draw_frame, save_gif, save_mp4, side_by_side
from warehouse.runner import Runner


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["rule_based", "hybrid", "compare"], default="compare")
    ap.add_argument("--robots", type=int, default=24)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=0, help="steps to run before recording")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--cell", type=int, default=None, help="cell size in pixels")
    ap.add_argument("--model", type=str, default="models/hybrid_policy.npz")
    ap.add_argument("--gif", type=str, default=None, help="path of the GIF to save")
    ap.add_argument("--mp4", type=str, default=None, help="path of the MP4 to save")
    ap.add_argument("--live", action="store_true", help="open a live window")
    args = ap.parse_args()
    if not (args.live or args.gif or args.mp4):
        args.gif = f"media/{args.method}_{args.robots}.gif"
    methods = ["rule_based", "hybrid"] if args.method == "compare" else [args.method]
    cell = args.cell or (22 if len(methods) == 2 else 28)

    runners = [Runner(m, args.robots, args.seed, args.model) for m in methods]
    for _ in range(args.warmup):
        for r in runners:
            r.step()

    def frame():
        imgs = [draw_frame(r.env, cell, r.title) for r in runners]
        return imgs[0] if len(imgs) == 1 else side_by_side(*imgs)

    frames = []

    def advance() -> "Image":
        img = frame()
        if args.gif or args.mp4:
            frames.append(img)
        for r in runners:
            r.step()
        return img

    if args.live:
        import tkinter as tk
        from PIL import ImageTk

        root = tk.Tk()
        root.title("Warehouse robots")
        label = tk.Label(root, borderwidth=0)
        label.pack()
        done = {"steps": 0}

        def tick() -> None:
            if done["steps"] >= args.steps:
                return                      # leave the last frame on screen
            photo = ImageTk.PhotoImage(advance())
            label.configure(image=photo)
            label.image = photo             # keep a reference so it is not discarded
            done["steps"] += 1
            root.after(max(1, int(1000 / args.fps)), tick)

        root.after(0, tick)
        root.mainloop()                     # returns when the window is closed
    else:
        for _ in range(args.steps):
            advance()

    if args.gif and frames:
        save_gif(frames, args.gif, args.fps)
        print(f"saved {args.gif} ({len(frames)} frames)")
    if args.mp4 and frames:
        ok = save_mp4(frames, args.mp4, args.fps)
        print(f"saved {args.mp4}" if ok else "MP4 not saved: ffmpeg was not found on the PATH")
    for r in runners:
        m = r.env.metrics()
        print(f"{r.title}: delivered {m['delivered']} in {m['step']} steps "
              f"({m['throughput_per_1000']:.0f} per 1000 steps), blocked {100 * m['wait_fraction']:.0f}%")


if __name__ == "__main__":
    main()
