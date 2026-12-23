import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from cog import BasePredictor, Input, Path
from depth_anything_3.api import DepthAnything3
from PIL import Image, ImageOps, ImageSequence


def guided_upsample(disp, rgb, radius, eps=1e-3):
    """Upscale disparity and snap its edges to the full-res image."""
    h, w = rgb.shape[:2]
    p = cv2.resize(disp, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    box = lambda x: cv2.boxFilter(x, -1, (2 * radius + 1, 2 * radius + 1))
    mg, mp = box(g), box(p)
    a = (box(g * p) - mg * mp) / (box(g * g) - mg * mg + eps)
    b = mp - a * mg
    return np.clip(box(a) * g + box(b), 0, 1)


def warp(img, disp, shift):
    """Forward warp. img: 3xHxW, disp: HxW in [0,1] (1 = near), shift: HxW px.
    Near pixels win collisions; holes are filled from the background side."""
    _, h, w = img.shape
    xs = torch.arange(w, device=img.device).expand(h, w)
    tx = (xs + shift).round().long().clamp(0, w - 1)
    key = (disp * 65535).long() * w + xs          # depth first, source x second
    zbuf = torch.full((h, w), -1, device=img.device, dtype=torch.long)
    zbuf.scatter_reduce_(1, tx, key, reduce="amax", include_self=True)
    valid = zbuf >= 0
    src = torch.where(valid, zbuf % w, 0)
    zd = torch.where(valid, zbuf // w, 0)

    left = torch.where(valid, xs, -1).cummax(1).values
    right = w - 1 - torch.where(valid, w - 1 - xs, -1).flip(1).cummax(1).values.flip(1)
    has_l, has_r = left >= 0, right < w
    l, r = left.clamp(0, w - 1), right.clamp(0, w - 1)
    use_l = has_l & (~has_r | (zd.gather(1, l) <= zd.gather(1, r)))
    pick = torch.where(use_l, l, r)
    src = src.gather(1, pick)
    return img.gather(2, src.expand(3, h, w))


class Predictor(BasePredictor):
    def setup(self):
        self.device = "cuda"
        self.model = DepthAnything3.from_pretrained("/weights").to(self.device).eval()

    def estimate(self, rgb, res):
        pred = self.model.inference(
            [rgb], process_res=res, process_res_method="upper_bound_resize"
        )
        depth = np.asarray(pred.depth[0], dtype=np.float32)
        sky = getattr(pred, "sky", None)
        sky = np.zeros(depth.shape, bool) if sky is None else np.asarray(sky[0]) > 0.5
        disp = 1.0 / np.maximum(depth, 1e-3)
        ground = disp[~sky] if (~sky).any() else disp.ravel()
        lo, hi = np.percentile(ground, [1, 99])
        return disp, sky, float(lo), float(hi)

    def views(self, rgb, disp, offsets, max_px, convergence):
        """offsets: eye positions, -0.5 = left eye, +0.5 = right eye."""
        h, w = rgb.shape[:2]
        ss = 2  # horizontal supersampling for smooth sub-pixel shifts
        img = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float()
        img = torch.nn.functional.interpolate(
            img[None], (h, w * ss), mode="bilinear", align_corners=False)[0]
        d = torch.from_numpy(disp).to(self.device)
        d = torch.nn.functional.interpolate(
            d[None, None], (h, w * ss), mode="nearest")[0, 0]
        out = []
        for o in offsets:
            shift = -o * (d - convergence) * max_px * ss
            v = warp(img, d, shift)
            v = torch.nn.functional.interpolate(v[None], (h, w), mode="area")[0]
            out.append(v.round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy())
        return out

    def predict(
        self,
        media: Path = Input(description="Image or animated GIF"),
        mode: str = Input(
            default="sbs",
            choices=["sbs", "half_sbs", "cross_eye", "anaglyph", "depth", "wiggle"],
            description="wiggle is for still images only",
        ),
        strength: float = Input(default=2.5, ge=0, le=8,
                                description="Max parallax, % of width"),
        convergence: float = Input(default=0.5, ge=0, le=1,
                                   description="0 = everything pops out, 1 = everything recedes"),
        depth_resolution: int = Input(default=1008, choices=[504, 756, 1008, 1512]),
        temporal_smoothing: float = Input(default=0.6, ge=0, le=0.95,
                                          description="GIF flicker reduction"),
        animation_format: str = Input(default="gif", choices=["gif", "mp4"],
                                      description="mp4 keeps far better color"),
        max_side: int = Input(default=2048, ge=256, le=4096),
        max_frames: int = Input(default=200, ge=1, le=600),
    ) -> Path:
        source = Image.open(str(media))
        animated = source.format in ("GIF", "WEBP", "PNG") and getattr(source, "is_animated", False)
        if animated and mode == "wiggle":
            raise ValueError("wiggle only works on still images")
        if animated and source.n_frames > max_frames:
            raise ValueError(f"{source.n_frames} frames; max_frames is {max_frames}")

        def prepare(frame):
            rgba = frame.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, "white")
            im = Image.alpha_composite(bg, rgba).convert("RGB")
            im.thumbnail((max_side, max_side), Image.LANCZOS)
            return np.array(im)

        if animated:
            frames, durations = [], []
            for f in ImageSequence.Iterator(source):
                durations.append(f.info.get("duration") or 100)
                frames.append(prepare(f))
        else:
            frames, durations = [prepare(ImageOps.exif_transpose(source))], [100]

        results = []
        ema_lo = ema_hi = prev_rgb = prev_disp = None
        a = temporal_smoothing
        for rgb in frames:
            raw, sky, lo, hi = self.estimate(rgb, depth_resolution)
            # smooth the depth range so the scene doesn't "breathe"
            ema_lo = lo if ema_lo is None else a * ema_lo + (1 - a) * lo
            ema_hi = hi if ema_hi is None else a * ema_hi + (1 - a) * hi
            d = np.clip((raw - ema_lo) / max(ema_hi - ema_lo, 1e-6), 0, 1)
            d[sky] = 0
            radius = max(2, round(max(rgb.shape[:2]) / depth_resolution * 3))
            d = guided_upsample(d.astype(np.float32), rgb, radius)
            # blend with the last frame only where pixels haven't moved
            if prev_disp is not None:
                diff = np.abs(rgb.astype(np.float32) - prev_rgb).mean(2)
                keep = a * np.exp(-((diff / 12) ** 2))
                d = (keep * prev_disp + (1 - keep) * d).astype(np.float32)
            prev_rgb, prev_disp = rgb.astype(np.float32), d

            max_px = strength / 100 * rgb.shape[1]
            if mode == "depth":
                gray = (d * 255).astype(np.uint8)
                results.append(np.repeat(gray[..., None], 3, axis=2))
            elif mode == "wiggle":
                offsets = 0.5 * np.sin(np.linspace(0, 2 * np.pi, 24, endpoint=False))
                results = self.views(rgb, d, offsets, max_px, convergence)
                durations = [50] * len(results)
            else:
                L, R = self.views(rgb, d, [-0.5, 0.5], max_px, convergence)
                if mode == "anaglyph":
                    out = R.copy()
                    out[..., 0] = L[..., 0]
                elif mode == "cross_eye":
                    out = np.concatenate([R, L], axis=1)
                else:
                    out = np.concatenate([L, R], axis=1)
                    if mode == "half_sbs":
                        out = cv2.resize(out, (rgb.shape[1], rgb.shape[0]),
                                         interpolation=cv2.INTER_AREA)
                results.append(out)

        if len(results) == 1:
            path = "/tmp/out.png"
            Image.fromarray(results[0]).save(path)
        elif animation_format == "mp4":
            path = "/tmp/out.mp4"
            # GIF timing is per frame, so resample to a constant 50 fps
            with imageio.get_writer(path, fps=50, codec="libx264",
                                    quality=9, macro_block_size=1) as writer:
                elapsed, written = 0, 0
                for frame, ms in zip(results, durations):
                    h, w = frame.shape[:2]
                    frame = frame[: h - h % 2, : w - w % 2]
                    elapsed += ms
                    while written < round(elapsed / 20):
                        writer.append_data(frame)
                        written += 1
        else:
            path = "/tmp/out.gif"
            ims = [Image.fromarray(f).quantize(256, method=Image.Quantize.MEDIANCUT,
                                               dither=Image.Dither.FLOYDSTEINBERG)
                   for f in results]
            ims[0].save(path, save_all=True, append_images=ims[1:],
                        duration=durations, loop=source.info.get("loop", 0),
                        disposal=1)
        return Path(path)
