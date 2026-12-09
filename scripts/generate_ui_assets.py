#!/usr/bin/env python3
"""
Pure-stdlib PBR-shaded boutique hardware UI asset generator for PhysBox Acoustic VST:
  - assets/ui/faceplate_bg.png  (640x420 warm-obsidian anodized brushed aluminum faceplate)
  - assets/ui/knob_cap.png      (224x224 RGBA orthographic machined knurled aluminum knob cap)

Zero external Python dependencies; output PNGs are embedded directly via `include_bytes!`.
"""

import math
import os
import random
import struct
import zlib


def write_png(path: str, width: int, height: int, rgba_bytes: bytes, has_alpha: bool) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    color_type = 6 if has_alpha else 2
    bpp = 4 if has_alpha else 3
    stride = width * bpp
    raw = bytearray((stride + 1) * height)
    for y in range(height):
        row_dst = y * (stride + 1)
        row_src = y * stride
        raw[row_dst] = 0  # filter type None
        raw[row_dst + 1 : row_dst + 1 + stride] = rgba_bytes[row_src : row_src + stride]

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    compressed = zlib.compress(bytes(raw), level=9)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)
    print(f"Saved {path} ({len(png) // 1024} KB)")


def clamp_u8(v: float) -> int:
    if v <= 0.0:
        return 0
    if v >= 255.0:
        return 255
    return int(v + 0.5)


def generate_faceplate(path: str, width: int = 640, height: int = 420) -> None:
    rng = random.Random(42)
    out = bytearray(width * height * 3)

    # Precompute horizontal brushed-metal row bias + smoothed streak noise
    row_bias = [rng.gauss(0.0, 0.9) for _ in range(height)]
    inv_w = 1.0 / (width - 1)
    inv_h = 1.0 / (height - 1)

    idx = 0
    for y in range(height):
        ny = y * inv_h
        dy = (ny - 0.34) * 1.92
        dy2 = dy * dy
        sheen_y = math.exp(-(((ny - 0.14) / 0.28) ** 2))
        top_edge = math.exp(-y / 2.4) * 16.0
        bot_edge = math.exp(-(height - 1 - y) / 3.0) * -6.5
        rb = row_bias[y]

        # Generate smooth horizontal streak for this scanline (AR(1) filter)
        streak = rng.gauss(0.0, 1.0)
        for x in range(width):
            nx = x * inv_w
            dx = (nx - 0.5) * 1.85
            dist2 = dx * dx + dy2
            vignette = max(0.54, min(1.04, 1.0 - 0.34 * dist2))
            sheen = 0.085 * sheen_y * math.exp(-(((nx - 0.5) / 0.65) ** 2))

            streak = 0.88 * streak + 0.12 * rng.gauss(0.0, 2.2)
            grain = (0.55 * streak + 0.45 * rb) * 0.017

            side_edge = (math.exp(-x / 2.5) + math.exp(-(width - 1 - x) / 2.5)) * 6.5
            lum = vignette + sheen + grain

            r = 21.0 * lum + sheen * 24.0 + grain * 42.0 + top_edge * 0.85 + bot_edge + side_edge * 0.7
            g = 21.2 * lum + sheen * 24.0 + grain * 42.0 + top_edge * 0.85 + bot_edge + side_edge * 0.7
            b = 22.0 * lum + sheen * 25.0 + grain * 42.0 + top_edge * 0.88 + bot_edge + side_edge * 0.72

            out[idx] = clamp_u8(r)
            out[idx + 1] = clamp_u8(g)
            out[idx + 2] = clamp_u8(b)
            idx += 3

    write_png(path, width, height, bytes(out), has_alpha=False)


def generate_knob_cap(path: str, size: int = 224) -> None:
    # 2x2 subpixel supersampling per pixel for crisp anti-aliased knurling
    out = bytearray(size * size * 4)

    # Studio lights: cool top-left key + soft bottom-right rim
    l1x, l1y, l1z = -0.55, -0.62, 0.56
    l1n = math.sqrt(l1x * l1x + l1y * l1y + l1z * l1z)
    l1x, l1y, l1z = l1x / l1n, l1y / l1n, l1z / l1n

    l2x, l2y, l2z = 0.52, 0.58, 0.63
    l2n = math.sqrt(l2x * l2x + l2y * l2y + l2z * l2z)
    l2x, l2y, l2z = l2x / l2n, l2y / l2n, l2z / l2n

    h1x, h1y, h1z = l1x, l1y, l1z + 1.0
    h1n = math.sqrt(h1x * h1x + h1y * h1y + h1z * h1z)
    h1x, h1y, h1z = h1x / h1n, h1y / h1n, h1z / h1n

    half = size * 0.5
    r_outer = 0.84
    r_knurl_in = 0.75
    r_chamfer_in = 0.68
    r_inner_dish = 0.65
    teeth = 54.0
    aa = 0.012
    offsets = (-0.25, 0.25)

    idx = 0
    for y in range(size):
        for x in range(size):
            acc_r = acc_g = acc_b = acc_a = 0.0
            for oy in offsets:
                ny = (y + 0.5 + oy - half) / half
                for ox in offsets:
                    nx = (x + 0.5 + ox - half) / half
                    r = math.hypot(nx, ny)
                    theta = math.atan2(ny, nx)

                    # Soft cast drop shadow beneath knob
                    r_sh = math.hypot(nx, ny - 0.048)
                    sh_t = max(0.0, min(1.0, (0.95 - r_sh) / 0.17))
                    shadow_a = (sh_t ** 2.2) * 0.72

                    knurl_wave = math.sin(theta * teeth)
                    r_eff = r_outer + 0.011 * knurl_wave
                    body_mask = max(0.0, min(1.0, (r_eff - r) / aa))

                    if body_mask <= 0.001:
                        out_a = shadow_a
                        col_r, col_g, col_b = 4.0, 4.0, 5.0
                    else:
                        inv_r = 1.0 / max(r, 1e-5)
                        ux, uy = nx * inv_r, ny * inv_r
                        tx, ty = -uy, ux

                        if r >= r_knurl_in:
                            knurl_slope = 0.58 * math.cos(theta * teeth)
                            rad_slope = 0.42 * max(0.0, min(1.0, (r - r_knurl_in) / (r_outer - r_knurl_in)))
                            sx = ux * rad_slope + tx * knurl_slope
                            sy = uy * rad_slope + ty * knurl_slope
                            sz = 0.65
                            knurl_ao = 0.78 + 0.22 * (0.5 + 0.5 * knurl_wave)
                            alb_r, alb_g, alb_b = 24.0 * knurl_ao, 24.5 * knurl_ao, 26.0 * knurl_ao
                            spec_pow, spec_str = 28.0, 64.0 * knurl_ao
                            aniso = 0.0
                        elif r >= r_chamfer_in:
                            sx, sy, sz = ux * 0.62, uy * 0.62, 0.78
                            alb_r, alb_g, alb_b = 84.0, 85.0, 88.0
                            spec_pow, spec_str = 42.0, 128.0
                            aniso = 0.0
                        else:
                            dish_slope = -0.18 * (r / r_chamfer_in)
                            sx, sy, sz = ux * dish_slope, uy * dish_slope, 0.98
                            alb_r, alb_g, alb_b = 29.0, 29.5, 31.0
                            spec_pow, spec_str = 28.0, 44.0
                            c2 = math.cos(2.0 * (theta + 0.72))
                            aniso = 0.065 * c2 * c2

                        sn = math.sqrt(sx * sx + sy * sy + sz * sz) + 1e-6
                        sx, sy, sz = sx / sn, sy / sn, sz / sn

                        ndotl1 = max(0.0, sx * l1x + sy * l1y + sz * l1z)
                        ndotl2 = max(0.0, sx * l2x + sy * l2y + sz * l2z)
                        ndoth1 = max(0.0, sx * h1x + sy * h1y + sz * h1z)

                        lathe = 0.032 * math.sin(r * 195.0) * max(0.15, min(1.0, 1.0 - r / r_chamfer_in))
                        dg = (r - r_inner_dish) / 0.018
                        groove_ao = 1.0 - 0.52 * math.exp(-dg * dg)

                        spec = (ndoth1 ** spec_pow) * spec_str
                        lighting = (0.42 + 0.78 * ndotl1 + 0.24 * ndotl2 + aniso + lathe) * groove_ao

                        kr = min(255.0, max(0.0, alb_r * lighting + spec * 0.98))
                        kg = min(255.0, max(0.0, alb_g * lighting + spec * 0.98))
                        kb = min(255.0, max(0.0, alb_b * lighting + spec * 1.00))

                        out_a = min(1.0, body_mask + shadow_a * (1.0 - body_mask))
                        if out_a > 1e-5:
                            col_r = (kr * body_mask + 4.0 * shadow_a * (1.0 - body_mask)) / out_a
                            col_g = (kg * body_mask + 4.0 * shadow_a * (1.0 - body_mask)) / out_a
                            col_b = (kb * body_mask + 5.0 * shadow_a * (1.0 - body_mask)) / out_a
                        else:
                            col_r = col_g = col_b = 0.0

                    acc_r += col_r * out_a
                    acc_g += col_g * out_a
                    acc_b += col_b * out_a
                    acc_a += out_a

            a_avg = acc_a * 0.25
            if a_avg > 1e-5:
                out[idx] = clamp_u8((acc_r * 0.25) / a_avg)
                out[idx + 1] = clamp_u8((acc_g * 0.25) / a_avg)
                out[idx + 2] = clamp_u8((acc_b * 0.25) / a_avg)
            else:
                out[idx] = 0
                out[idx + 1] = 0
                out[idx + 2] = 0
            out[idx + 3] = clamp_u8(a_avg * 255.0)
            idx += 4

    write_png(path, size, size, bytes(out), has_alpha=True)


def generate_glow_disc(path: str, size: int = 96) -> None:
    """Smooth radial Gaussian-falloff white-alpha texture for genuine optical neon bloom (zero banding)."""
    out = bytearray(size * size * 4)
    half = (size - 1) * 0.5
    idx = 0
    for y in range(size):
        ny = (y - half) / half
        for x in range(size):
            nx = (x - half) / half
            r2 = nx * nx + ny * ny
            if r2 >= 1.0:
                a = 0
            else:
                # Smooth Gaussian multiplied by smooth edge fade to 0 at r = 1.0
                edge = (1.0 - r2) ** 2
                a = clamp_u8(255.0 * math.exp(-4.2 * r2) * edge)
            out[idx] = 255
            out[idx + 1] = 255
            out[idx + 2] = 255
            out[idx + 3] = a
            idx += 4
    write_png(path, size, size, bytes(out), has_alpha=True)


def generate_neon_frame_glow(path: str, size: int = 128) -> None:
    """
    9-slice optical neon-tube rounded-rectangle glow texture (128x128 RGBA, pure white RGB +
    physically smooth exponential falloff alpha).
    Inner falloff reaches exact 0 well inside the 48px corner slice so the skipped center
    tile NEVER produces a visible seam!
    """
    out = bytearray(size * size * 4)
    pad = 24.0
    half_box = size * 0.5 - pad
    corner_r = 22.0  # At 0.55x draw scale -> 12.1px, matching CornerRadius::same(12) exactly!
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5

    idx = 0
    for y in range(size):
        py = abs(y - cy)
        for x in range(size):
            px = abs(x - cx)
            qx = px - (half_box - corner_r)
            qy = py - (half_box - corner_r)
            outside = math.hypot(max(qx, 0.0), max(qy, 0.0))
            inside = min(max(qx, qy), 0.0)
            sdf = outside + inside - corner_r  # 0 on tube centerline, >0 outside, <0 inside

            d = abs(sdf)
            if sdf >= 0.0:
                # Smooth outer atmospheric halo fading cleanly to 0 before texture edge (d=23)
                tight = math.exp(-(d * d) / (2.0 * 2.6 * 2.6))
                wide = 0.45 * math.exp(-d / 6.5)
                fade = max(0.0, min(1.0, (23.0 - d) / 6.0))
                intensity = min(1.0, (tight + wide) * fade)
            else:
                # Tighter inner glass reflection fading strictly to 0 by d=14 (well inside 24px inner slice!)
                tight = math.exp(-(d * d) / (2.0 * 2.4 * 2.4))
                wide = 0.30 * math.exp(-d / 4.2)
                fade = max(0.0, min(1.0, (14.0 - d) / 5.0))
                intensity = min(1.0, (tight + wide) * fade)

            out[idx] = 255
            out[idx + 1] = 255
            out[idx + 2] = 255
            out[idx + 3] = clamp_u8(intensity * 255.0)
            idx += 4

    write_png(path, size, size, bytes(out), has_alpha=True)


if __name__ == "__main__":
    os.makedirs("assets/ui", exist_ok=True)
    generate_faceplate("assets/ui/faceplate_bg.png")
    generate_knob_cap("assets/ui/knob_cap.png")
    generate_glow_disc("assets/ui/glow_disc.png")
    generate_neon_frame_glow("assets/ui/neon_frame_glow.png")
