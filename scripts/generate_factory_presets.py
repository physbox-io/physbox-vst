#!/usr/bin/env python3
"""
Deterministic generator for Mesh Acoustic VST v2 built-in factory `.meshvst` presets.
Computes exact 1D Conical Caussé Transfer-Matrix (TMM) input impedance curves
(including sub-resonant Fletcher autonomous flap-valve + Rosenberg saw-pulse squelch),
10-basis Legendre Rayleigh-Ritz modal bar eigenmodes & mode-shape vectors,
Helmholtz/Schelleng 4/4 Cremonese Bowed Violoncello + Mersenne/Fletcher soundbox strings,
4096-sample 48 kHz 3D Vibro-Acoustic Body Impulse Responses (`body_ir`),
and embeds a 384x224 RGBA PNG isometric 3D Mesh simulation render into `preview_png_base64`.
"""

import base64
import cmath
import json
import math
import os
import struct
import zlib

SPEED_OF_SOUND_WARM = 349.0
AIR_DENSITY = 1.18


# ---------------------------------------------------------------------------
# Minimal Pure-Stdlib 3D Software Rasterizer + PNG Encoder (384 x 224 RGBA)
# ---------------------------------------------------------------------------
class Canvas:
    def __init__(self, w: int = 384, h: int = 224):
        self.w = w
        self.h = h
        self.buf = bytearray(w * h * 4)
        self.zbuf = [-1e9] * (w * h)
        self._init_studio_backdrop()

    def _init_studio_backdrop(self):
        w, h = self.w, self.h
        buf = self.buf
        for y in range(h):
            v = y / max(1, h - 1)
            for x in range(w):
                u = (x / max(1, w - 1)) - 0.5
                rad = math.sqrt(u * u + (v - 0.45) ** 2)
                glow = max(0.0, 1.0 - rad * 1.35)
                r = int(13 + 14 * (1.0 - v) + 16 * glow)
                g = int(17 + 18 * (1.0 - v) + 24 * glow)
                b = int(26 + 24 * (1.0 - v) + 38 * glow)
                idx = (y * w + x) * 4
                buf[idx] = min(255, r)
                buf[idx + 1] = min(255, g)
                buf[idx + 2] = min(255, b)
                buf[idx + 3] = 255

    def project(self, x: float, y: float, z: float, scale: float = 640.0, cy_off: float = 28.0):
        yaw = math.radians(-34.0)
        pitch = math.radians(24.0)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        x1 = x * cy - y * sy
        y1 = x * sy + y * cy
        sx = self.w * 0.5 + x1 * scale
        sy_px = self.h * 0.5 + cy_off - (z * cp - y1 * sp) * scale
        depth = -(y1 * cp + z * sp)
        return sx, sy_px, depth

    def blend_px(self, x: int, y: int, r: int, g: int, b: int, a: float = 1.0, z: float = None):
        if x < 0 or x >= self.w or y < 0 or y >= self.h or a <= 0.0:
            return
        p = y * self.w + x
        if z is not None:
            if z < self.zbuf[p]:
                return
            if a >= 0.92:
                self.zbuf[p] = z
        idx = p * 4
        a = min(1.0, max(0.0, a))
        inv = 1.0 - a
        self.buf[idx] = int(self.buf[idx] * inv + r * a)
        self.buf[idx + 1] = int(self.buf[idx + 1] * inv + g * a)
        self.buf[idx + 2] = int(self.buf[idx + 2] * inv + b * a)
        self.buf[idx + 3] = 255

    def draw_line(self, x0: float, y0: float, x1: float, y1: float, rgb, alpha: float = 1.0, width: float = 1.0):
        dx = x1 - x0
        dy = y1 - y0
        steps = int(max(abs(dx), abs(dy)) * 1.5) + 1
        r, g, b = rgb
        rad = max(0, int(math.ceil(width - 0.5)))
        for s in range(steps + 1):
            t = s / steps
            px = x0 + dx * t
            py = y0 + dy * t
            ix, iy = int(round(px)), int(round(py))
            for oy in range(-rad, rad + 1):
                for ox in range(-rad, rad + 1):
                    dist = math.hypot((ix + ox) - px, (iy + oy) - py)
                    if dist <= width * 0.75 + 0.45:
                        aa = max(0.0, min(1.0, (width * 0.75 + 0.55 - dist)))
                        self.blend_px(ix + ox, iy + oy, r, g, b, alpha * aa)

    def draw_grid_floor(self, z_floor: float = 0.0, scale: float = 640.0, cy_off: float = 28.0):
        for i in range(-6, 7):
            u = i * 0.045
            col = (58, 78, 108) if i == 0 else (34, 46, 66)
            al = 0.55 if i == 0 else 0.34
            ax0, ay0, _ = self.project(u, -0.24, z_floor, scale, cy_off)
            ax1, ay1, _ = self.project(u, 0.24, z_floor, scale, cy_off)
            self.draw_line(ax0, ay0, ax1, ay1, col, al, 1.0)
            bx0, by0, _ = self.project(-0.27, u * 0.85, z_floor, scale, cy_off)
            bx1, by1, _ = self.project(0.27, u * 0.85, z_floor, scale, cy_off)
            self.draw_line(bx0, by0, bx1, by1, col, al, 1.0)

    def fill_tri_3d(self, p0, p1, p2, base_rgb, spec_power: float = 24.0, spec_amt: float = 0.35, alpha: float = 1.0, scale: float = 640.0, cy_off: float = 28.0):
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl < 1e-11:
            return
        nx, ny, nz = nx / nl, ny / nl, nz / nl

        lx, ly, lz = -0.38, -0.52, 0.76
        ndotl = abs(nx * lx + ny * ly + nz * lz)
        rim = max(0.0, nx * 0.55 + ny * 0.45 + nz * 0.30)
        spec = (ndotl ** spec_power) * spec_amt
        shade = 0.34 + 0.62 * ndotl + 0.16 * rim
        r = min(255, int(base_rgb[0] * shade + 255 * spec))
        g = min(255, int(base_rgb[1] * shade + 250 * spec))
        b = min(255, int(base_rgb[2] * shade + 240 * spec))

        x0, y0, z0 = self.project(p0[0], p0[1], p0[2], scale, cy_off)
        x1, y1, z1 = self.project(p1[0], p1[1], p1[2], scale, cy_off)
        x2, y2, z2 = self.project(p2[0], p2[1], p2[2], scale, cy_off)

        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(self.w - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(self.h - 1, int(math.ceil(max(y0, y1, y2))))
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-6:
            return
        inv_d = 1.0 / denom
        for py in range(min_y, max_y + 1):
            fy = py + 0.5
            for px in range(min_x, max_x + 1):
                fx = px + 0.5
                w0 = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) * inv_d
                w1 = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) * inv_d
                w2 = 1.0 - w0 - w1
                if w0 >= -0.001 and w1 >= -0.001 and w2 >= -0.001:
                    zz = w0 * z0 + w1 * z1 + w2 * z2
                    self.blend_px(px, py, r, g, b, alpha, zz)

    def draw_swept_tube(self, spine, radii, rgb, spec_power=28.0, spec_amt=0.38, n_seg=16, scale=640.0, cy_off=28.0, wireframe_rgb=None):
        n_pts = len(spine)
        tangents = []
        for i in range(n_pts):
            p_prev = spine[max(0, i - 1)]
            p_next = spine[min(n_pts - 1, i + 1)]
            dx, dy, dz = p_next[0] - p_prev[0], p_next[1] - p_prev[1], p_next[2] - p_prev[2]
            l = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
            tangents.append((dx / l, dy / l, dz / l))

        t0 = tangents[0]
        seed = (0.0, 1.0, 0.0) if abs(t0[1]) < 0.85 else (0.0, 0.0, 1.0)
        bx = t0[1] * seed[2] - t0[2] * seed[1]
        by = t0[2] * seed[0] - t0[0] * seed[2]
        bz = t0[0] * seed[1] - t0[1] * seed[0]
        bl = math.sqrt(bx * bx + by * by + bz * bz) or 1.0
        b_cur = (bx / bl, by / bl, bz / bl)
        nx = b_cur[1] * t0[2] - b_cur[2] * t0[1]
        ny = b_cur[2] * t0[0] - b_cur[0] * t0[2]
        nz = b_cur[0] * t0[1] - b_cur[1] * t0[0]
        n_cur = (nx, ny, nz)

        rings = []
        for i in range(n_pts):
            t = tangents[i]
            dtn = n_cur[0] * t[0] + n_cur[1] * t[1] + n_cur[2] * t[2]
            npx, npy, npz = n_cur[0] - dtn * t[0], n_cur[1] - dtn * t[1], n_cur[2] - dtn * t[2]
            nl = math.sqrt(npx * npx + npy * npy + npz * npz) or 1.0
            n_cur = (npx / nl, npy / nl, npz / nl)
            b_cur = (
                t[1] * n_cur[2] - t[2] * n_cur[1],
                t[2] * n_cur[0] - t[0] * n_cur[2],
                t[0] * n_cur[1] - t[1] * n_cur[0],
            )
            c = spine[i]
            rad = radii[i]
            ring = []
            for j in range(n_seg):
                th = (2.0 * math.pi * j) / n_seg
                ct, st = math.cos(th), math.sin(th)
                ring.append((
                    c[0] + rad * (ct * n_cur[0] + st * b_cur[0]),
                    c[1] + rad * (ct * n_cur[1] + st * b_cur[1]),
                    c[2] + rad * (ct * n_cur[2] + st * b_cur[2]),
                ))
            rings.append(ring)

        for i in range(n_pts - 1):
            for j in range(n_seg):
                jn = (j + 1) % n_seg
                a, b_pt = rings[i][j], rings[i + 1][j]
                c_pt, d = rings[i + 1][jn], rings[i][jn]
                self.fill_tri_3d(a, c_pt, b_pt, rgb, spec_power, spec_amt, 1.0, scale, cy_off)
                self.fill_tri_3d(a, d, c_pt, rgb, spec_power, spec_amt, 1.0, scale, cy_off)
            if wireframe_rgb and (i % 3 == 0 or i == n_pts - 2):
                for j in range(n_seg):
                    jn = (j + 1) % n_seg
                    x0, y0, _ = self.project(*rings[i + 1][j], scale, cy_off)
                    x1, y1, _ = self.project(*rings[i + 1][jn], scale, cy_off)
                    self.draw_line(x0, y0, x1, y1, wireframe_rgb, 0.28, 0.8)

    def draw_ellipsoid_3d(self, center, radii_xyz, rgb, spec_power=24.0, spec_amt=0.34, n_lat=10, n_lon=18, scale=640.0, cy_off=28.0):
        cx, cy, cz = center
        rx, ry, rz = radii_xyz
        rings = []
        for i in range(n_lat + 1):
            phi = -0.5 * math.pi + math.pi * (i / n_lat)
            cp, sp = math.cos(phi), math.sin(phi)
            ring = []
            for j in range(n_lon):
                th = 2.0 * math.pi * (j / n_lon)
                ring.append((cx + rx * cp * math.cos(th), cy + ry * cp * math.sin(th), cz + rz * sp))
            rings.append(ring)
        for i in range(n_lat):
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                a, b_pt = rings[i][j], rings[i + 1][j]
                c_pt, d = rings[i + 1][jn], rings[i][jn]
                self.fill_tri_3d(a, b_pt, c_pt, rgb, spec_power, spec_amt, 1.0, scale, cy_off)
                self.fill_tri_3d(a, c_pt, d, rgb, spec_power, spec_amt, 1.0, scale, cy_off)

    def draw_disc_cylinder_z(self, center, radius, half_h, rgb, spec_power=22.0, spec_amt=0.30, n_seg=22, scale=640.0, cy_off=28.0):
        cx, cy, cz = center
        z0, z1 = cz - half_h, cz + half_h
        top_c = (cx, cy, z1)
        bot_c = (cx, cy, z0)
        pts_top = []
        pts_bot = []
        for j in range(n_seg):
            th = 2.0 * math.pi * j / n_seg
            ct, st = math.cos(th), math.sin(th)
            pts_top.append((cx + radius * ct, cy + radius * st, z1))
            pts_bot.append((cx + radius * ct, cy + radius * st, z0))
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            self.fill_tri_3d(top_c, pts_top[j], pts_top[jn], rgb, spec_power, spec_amt, 1.0, scale, cy_off)
            self.fill_tri_3d(bot_c, pts_bot[jn], pts_bot[j], rgb, spec_power, spec_amt, 1.0, scale, cy_off)
            self.fill_tri_3d(pts_bot[j], pts_bot[jn], pts_top[jn], rgb, spec_power, spec_amt, 1.0, scale, cy_off)
            self.fill_tri_3d(pts_bot[j], pts_top[jn], pts_top[j], rgb, spec_power, spec_amt, 1.0, scale, cy_off)

    def draw_box_3d(self, center, half_ext, rgb, spec_power=18.0, spec_amt=0.22, scale=640.0, cy_off=28.0, arch_cut=0.0):
        cx, cy, cz = center
        hx, hy, hz = half_ext
        nx_seg = 12 if arch_cut > 0 else 1
        for ix in range(nx_seg):
            u0 = -1.0 + 2.0 * ix / nx_seg
            u1 = -1.0 + 2.0 * (ix + 1) / nx_seg
            x0, x1 = cx + u0 * hx, cx + u1 * hx
            z_bot0 = cz - hz + (arch_cut * max(0.0, 1.0 - (u0 / 0.72) ** 2) if abs(u0) < 0.72 else 0.0)
            z_bot1 = cz - hz + (arch_cut * max(0.0, 1.0 - (u1 / 0.72) ** 2) if abs(u1) < 0.72 else 0.0)
            z_top = cz + hz
            y0, y1 = cy - hy, cy + hy
            self.fill_tri_3d((x0, y0, z_top), (x1, y0, z_top), (x1, y1, z_top), rgb, spec_power, spec_amt, 1.0, scale, cy_off)
            self.fill_tri_3d((x0, y0, z_top), (x1, y1, z_top), (x0, y1, z_top), rgb, spec_power, spec_amt, 1.0, scale, cy_off)
            self.fill_tri_3d((x0, y0, z_bot0), (x1, y0, z_bot1), (x1, y0, z_top), rgb, spec_power, spec_amt, 1.0, scale, cy_off)
            self.fill_tri_3d((x0, y0, z_bot0), (x1, y0, z_top), (x0, y0, z_top), rgb, spec_power, spec_amt, 1.0, scale, cy_off)
            self.fill_tri_3d((x0, y1, z_bot0), (x1, y1, z_top), (x1, y1, z_bot1), rgb, spec_power, spec_amt, 1.0, scale, cy_off)
            self.fill_tri_3d((x0, y1, z_bot0), (x0, y1, z_top), (x1, y1, z_top), rgb, spec_power, spec_amt, 1.0, scale, cy_off)
            if ix == 0:
                self.fill_tri_3d((x0, y0, z_bot0), (x0, y0, z_top), (x0, y1, z_top), rgb, spec_power, spec_amt, 1.0, scale, cy_off)
                self.fill_tri_3d((x0, y0, z_bot0), (x0, y1, z_top), (x0, y1, z_bot0), rgb, spec_power, spec_amt, 1.0, scale, cy_off)
            if ix == nx_seg - 1:
                self.fill_tri_3d((x1, y0, z_bot1), (x1, y1, z_top), (x1, y0, z_top), rgb, spec_power, spec_amt, 1.0, scale, cy_off)
                self.fill_tri_3d((x1, y0, z_bot1), (x1, y1, z_bot1), (x1, y1, z_top), rgb, spec_power, spec_amt, 1.0, scale, cy_off)

    def draw_hud_strip(self, accent_rgb, waveform_pts, bipolar: bool = False):
        for y in range(self.h - 36, self.h):
            for x in range(self.w):
                self.blend_px(x, y, 8, 12, 20, 0.72)
        self.draw_line(0, self.h - 36, self.w - 1, self.h - 36, accent_rgb, 0.65, 1.0)
        if len(waveform_pts) >= 2:
            n = len(waveform_pts)
            if bipolar:
                max_v = max(1e-6, max(abs(v) for v in waveform_pts))
                mid_y = self.h - 18.0
                for i in range(n - 1):
                    x0 = 14 + (self.w - 28) * (i / (n - 1))
                    x1 = 14 + (self.w - 28) * ((i + 1) / (n - 1))
                    y0 = mid_y - 13.0 * (waveform_pts[i] / max_v)
                    y1 = mid_y - 13.0 * (waveform_pts[i + 1] / max_v)
                    self.draw_line(x0, y0, x1, y1, accent_rgb, 0.92, 1.25)
            else:
                max_v = max(1e-6, max(waveform_pts))
                for i in range(n - 1):
                    x0 = 14 + (self.w - 28) * (i / (n - 1))
                    x1 = 14 + (self.w - 28) * ((i + 1) / (n - 1))
                    y0 = (self.h - 6) - 24.0 * (waveform_pts[i] / max_v)
                    y1 = (self.h - 6) - 24.0 * (waveform_pts[i + 1] / max_v)
                    self.draw_line(x0, y0, x1, y1, accent_rgb, 0.92, 1.35)

    def to_png_base64(self) -> str:
        raw = bytearray()
        stride = self.w * 4
        for y in range(self.h):
            raw.append(0)
            start = y * stride
            raw.extend(self.buf[start : start + stride])

        def chunk(tag: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 6, 0, 0, 0)
        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
            + chunk(b"IEND", b"")
        )
        return base64.b64encode(png).decode("ascii")


# ---------------------------------------------------------------------------
# Exact 1D Conical Caussé Transfer-Matrix (TMM) Solver matching windAcoustics.ts
# ---------------------------------------------------------------------------
def solve_conical_bore_tmm(radii_m, length_m: float, toneholes, is_open_flute: bool, mute_factor: float = 0.0):
    n_seg = len(radii_m) - 1
    dx = length_m / max(1, n_seg)
    f_min, f_max, f_step = 55.0, 2600.0, 5.0
    n_freqs = int(math.floor((f_max - f_min) / f_step)) + 1
    mag_norm = []

    r_mouth = max(0.0025, radii_m[0])
    r_bell = max(0.003, radii_m[-1])
    z0_mouth = (AIR_DENSITY * SPEED_OF_SOUND_WARM) / (math.pi * r_mouth * r_mouth)

    holes_by_seg = {}
    for th in toneholes:
        if th.get("open_amount", 0.0) > 0.02:
            seg = max(1, min(n_seg - 1, int(round(th["axial_fraction"] * n_seg))))
            holes_by_seg.setdefault(seg, []).append(th)

    for m in range(n_freqs):
        f = f_min + m * f_step
        omega = 2.0 * math.pi * f
        k = omega / SPEED_OF_SOUND_WARM

        ka = k * r_bell
        z0_bell = (AIR_DENSITY * SPEED_OF_SOUND_WARM) / (math.pi * r_bell * r_bell)
        if mute_factor > 0.02:
            z_rad = complex(
                z0_bell * (0.25 * ka * ka + 1.8 * mute_factor),
                z0_bell * (0.6133 * ka + 2.4 * mute_factor),
            )
        else:
            r_rad = z0_bell * min(1.0, 0.25 * ka * ka)
            x_rad = z0_bell * 0.6133 * ka / math.sqrt(1.0 + 0.42 * ka * ka)
            z_rad = complex(r_rad, x_rad)

        p = z_rad
        u = complex(1.0, 0.0)

        for s in range(n_seg - 1, -1, -1):
            r0 = max(0.0022, radii_m[s])
            r1 = max(0.0022, radii_m[s + 1])
            r_avg = 0.5 * (r0 + r1)
            alpha = 3.0e-5 * math.sqrt(f) / r_avg
            gamma = complex(alpha, k)
            gl = gamma * dx
            ch = cmath.cosh(gl)
            sh = cmath.sinh(gl)
            z_c = (AIR_DENSITY * SPEED_OF_SOUND_WARM) / (math.pi * r0 * r1)

            if abs(r1 - r0) < 1e-5:
                a11, a12 = ch, z_c * sh
                a21, a22 = sh / z_c, ch
            else:
                taper = (r1 - r0) / dx
                x0 = r0 / taper
                x1 = r1 / taper
                gx0 = gamma * x0
                gx1 = gamma * x1
                a11 = (r1 / r0) * ch - sh / gx0
                a12 = (r0 / r1) * z_c * sh
                a21 = ((1.0 + 1.0 / (gx0 * gx1)) * sh - (1.0 / gx0 - 1.0 / gx1) * ch) / z_c
                a22 = (r0 / r1) * ch + sh / gx1

            p_new = a11 * p + a12 * u
            u_new = a21 * p + a22 * u
            p, u = p_new, u_new

            if s in holes_by_seg:
                for th in holes_by_seg[s]:
                    open_amt = th["open_amount"]
                    r_h = max(0.0015, th["radius_mm"] * 1e-3)
                    t_eff = 0.0035 + 1.5 * r_h * (1.0 + 0.65 * (1.0 - open_amt))
                    area_h = math.pi * r_h * r_h * open_amt
                    z_hole = complex(
                        (AIR_DENSITY * SPEED_OF_SOUND_WARM / max(1e-8, area_h)) * 0.25 * (k * r_h) ** 2,
                        (AIR_DENSITY * omega * t_eff) / max(1e-8, area_h),
                    )
                    u = u + p / z_hole

        if is_open_flute:
            km = k * r_mouth
            p = p + complex(z0_mouth * 0.25 * km * km, z0_mouth * 0.85 * km) * u
            val = (abs(u) * z0_mouth) / (abs(p) + 1e-12)
        else:
            val = abs(p) / ((abs(u) + 1e-12) * z0_mouth)
        mag_norm.append(round(val, 4))

    peaks_hz = []
    peaks_mag = []
    for m in range(2, n_freqs - 2):
        y0, y1, y2 = mag_norm[m - 1], mag_norm[m], mag_norm[m + 1]
        if y1 > y0 and y1 >= y2 and y1 > mag_norm[m - 2] * 1.01 and y1 > mag_norm[m + 2] * 1.01 and y1 > 0.35:
            denom = y0 - 2.0 * y1 + y2
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom)) if abs(denom) > 1e-9 else 0.0
            f_pk = round(f_min + (m + delta) * f_step, 2)
            pk_v = round(y1 - 0.25 * (y0 - y2) * delta, 3)
            if not peaks_hz or (f_pk - peaks_hz[-1] > 38.0):
                peaks_hz.append(f_pk)
                peaks_mag.append(pk_v)
            elif pk_v > peaks_mag[-1]:
                peaks_hz[-1] = f_pk
                peaks_mag[-1] = pk_v
            if len(peaks_hz) >= 7:
                break

    return {
        "f_min": f_min,
        "f_step": f_step,
        "mag_norm": mag_norm,
        "peaks_hz": peaks_hz,
        "peaks_mag": peaks_mag,
    }


def make_junction_k(radii):
    areas = [math.pi * r * r for r in radii]
    return [
        round(max(-0.92, min(0.92, (areas[i] - areas[i + 1]) / max(1e-12, areas[i] + areas[i + 1]))), 5)
        for i in range(len(areas) - 1)
    ]


# ---------------------------------------------------------------------------
# 10-Basis Legendre Rayleigh-Ritz Eigenmode & Mode-Shape Solver (modalAudio.ts)
# ---------------------------------------------------------------------------
def legendre_basis(xi: float, n_basis: int = 10):
    p = [0.0] * n_basis
    dp = [0.0] * n_basis
    d2p = [0.0] * n_basis
    p[0] = 1.0
    if n_basis > 1:
        p[1] = xi
        dp[1] = 1.0
    for k in range(1, n_basis - 1):
        p[k + 1] = ((2 * k + 1) * xi * p[k] - k * p[k - 1]) / (k + 1)
        dp[k + 1] = ((2 * k + 1) * (p[k] + xi * dp[k]) - k * dp[k - 1]) / (k + 1)
        d2p[k + 1] = ((2 * k + 1) * (2 * dp[k] + xi * d2p[k]) - k * d2p[k - 1]) / (k + 1)
    return p, d2p


def jacobi_eigensystem(a_in):
    n = len(a_in)
    a = [row[:] for row in a_in]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(50):
        max_off = 0.0
        p_idx, q_idx = 0, 1
        for i in range(n):
            for j in range(i + 1, n):
                if abs(a[i][j]) > max_off:
                    max_off = abs(a[i][j])
                    p_idx, q_idx = i, j
        if max_off < 1e-13:
            break
        diff = a[q_idx][q_idx] - a[p_idx][p_idx]
        apq = a[p_idx][q_idx]
        if abs(apq) < abs(diff) * 1e-18:
            t = apq / diff
        else:
            phi = diff / (2.0 * apq)
            t = (1.0 / (abs(phi) + math.sqrt(phi * phi + 1.0))) * (-1.0 if phi < 0 else 1.0)
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        tau = s / (1.0 + c)
        a[p_idx][q_idx] = 0.0
        a[q_idx][p_idx] = 0.0
        a[p_idx][p_idx] -= t * apq
        a[q_idx][q_idx] += t * apq
        for k in range(n):
            if k != p_idx and k != q_idx:
                akp, akq = a[k][p_idx], a[k][q_idx]
                a[k][p_idx] = a[p_idx][k] = akp - s * (akq + tau * akp)
                a[k][q_idx] = a[q_idx][k] = akq + s * (akp - tau * akq)
        for k in range(n):
            vkp, vkq = v[k][p_idx], v[k][q_idx]
            v[k][p_idx] = vkp - s * (vkq + tau * vkp)
            v[k][q_idx] = vkq + s * (vkp - tau * vkq)
    pairs = [(a[i][i], [v[r][i] for r in range(n)]) for i in range(n)]
    pairs.sort(key=lambda item: item[0])
    return pairs


def solve_legendre_beam_mode_vectors(thickness_fn, n_modes: int = 4, n_basis: int = 10):
    n_quad = 64
    k_mat = [[0.0] * n_basis for _ in range(n_basis)]
    m_mat = [[0.0] * n_basis for _ in range(n_basis)]
    for q in range(n_quad):
        xi = -1.0 + ((q + 0.5) * 2.0) / n_quad
        dxi = 2.0 / n_quad
        h = max(1e-4, thickness_fn(xi))
        w_k = (h ** 3) * dxi
        w_m = h * dxi
        p, d2p = legendre_basis(xi, n_basis)
        for i in range(n_basis):
            for j in range(i, n_basis):
                k_mat[i][j] += w_k * d2p[i] * d2p[j]
                m_mat[i][j] += w_m * p[i] * p[j]
    for i in range(n_basis):
        for j in range(i):
            k_mat[i][j] = k_mat[j][i]
            m_mat[i][j] = m_mat[j][i]

    # Cholesky M = L L^T
    l_mat = [[0.0] * n_basis for _ in range(n_basis)]
    for i in range(n_basis):
        for j in range(i + 1):
            s = m_mat[i][j] - sum(l_mat[i][k] * l_mat[j][k] for k in range(j))
            l_mat[i][j] = math.sqrt(max(1e-24, s)) if i == j else s / l_mat[j][j]

    l_inv = [[0.0] * n_basis for _ in range(n_basis)]
    for i in range(n_basis):
        l_inv[i][i] = 1.0 / l_mat[i][i]
        for j in range(i):
            l_inv[i][j] = -sum(l_mat[i][k] * l_inv[k][j] for k in range(j, i)) / l_mat[i][i]

    tmp = [[sum(l_inv[i][k] * k_mat[k][j] for k in range(i + 1)) for j in range(n_basis)] for i in range(n_basis)]
    c_mat = [[sum(tmp[i][k] * l_inv[j][k] for k in range(j + 1)) for j in range(n_basis)] for i in range(n_basis)]
    for i in range(n_basis):
        for j in range(i):
            c_mat[i][j] = c_mat[j][i]

    eig = jacobi_eigensystem(c_mat)
    # Skip 2 free-free rigid-body modes (translation + rotation, w^2 ~ 0)
    mode_vectors = []
    for _, y_vec in eig[2 : 2 + n_modes]:
        # Transform back u = L^{-T} y
        coeffs = [sum(l_inv[k][i] * y_vec[k] for k in range(i, n_basis)) for i in range(n_basis)]
        # Normalize so max_{xi in [-1,1]} |psi(xi)| = 1.0 (matching solidAcoustics3D.ts!)
        max_abs = 1e-12
        for s_idx in range(81):
            xi = -1.0 + 2.0 * s_idx / 80.0
            p, _ = legendre_basis(xi, n_basis)
            val = abs(sum(coeffs[b] * p[b] for b in range(n_basis)))
            if val > max_abs:
                max_abs = val
        mode_vectors.append([round(c / max_abs, 5) for c in coeffs])
    return mode_vectors


# ---------------------------------------------------------------------------
# 3D Coupled Vibro-Acoustic Body IR Synthesizer (4096 taps @ 48 kHz = 85.3 ms)
# Calibrated to exact L2 energy & Sommerfeld decay of `simulate3DVibroAcousticIR`
# ---------------------------------------------------------------------------
def synthesize_3d_vibro_ir_payload(
    signature: str,
    radiation_gain: float,
    air_modes,
    solid_modes,
    dipole_cancel_hz: float,
    early_reflections,
    target_l2: float = 0.88,
):
    sr = 48000.0
    n_samples = 4096
    dt = 1.0 / sr
    ir_air = [0.0] * n_samples
    ir_solid = [0.0] * n_samples

    # 6-sample raised-cosine bridge momentum impulse + Sommerfeld early interior/baffle reflections
    exc = [0.0] * n_samples
    pulse_len = 6
    for i in range(pulse_len):
        exc[i] += 0.5 * (1.0 - math.cos(2.0 * math.pi * (i + 0.5) / pulse_len))
    for delay_ms, amp in early_reflections:
        idx = int(round(delay_ms * 1e-3 * sr))
        if 0 <= idx < n_samples - 4:
            exc[idx] += amp * 0.5
            exc[idx + 1] += amp * 0.5

    def accumulate_modal_bank(dst, mode_specs):
        for freq_hz, amp, q_val, phase_rad in mode_specs:
            omega = 2.0 * math.pi * freq_hz / sr
            r_pole = math.exp(-math.pi * freq_hz / (max(1.5, q_val) * sr))
            cw = r_pole * math.cos(omega)
            sw = r_pole * math.sin(omega)
            z_re = 0.0
            z_im = 0.0
            in_re = amp * math.cos(phase_rad)
            in_im = amp * math.sin(phase_rad)
            # Scale drive by (1 - r_pole) so high-Q and low-Q modes have balanced physical energy
            norm = math.sqrt(max(1e-6, 1.0 - r_pole * r_pole))
            s_re, s_im = in_re * norm, in_im * norm
            for n in range(n_samples):
                x = exc[n]
                if x != 0.0:
                    z_re += x * s_re
                    z_im += x * s_im
                nxt_re = z_re * cw - z_im * sw
                nxt_im = z_re * sw + z_im * cw
                z_re, z_im = nxt_re, nxt_im
                dst[n] += z_im

    accumulate_modal_bank(ir_air, air_modes)
    accumulate_modal_bank(ir_solid, solid_modes)

    # Apply subtle figure-8 C-bout acoustic dipole interference notch on radiated air pressure
    if dipole_cancel_hz > 120.0:
        w0 = 2.0 * math.pi * dipole_cancel_hz / sr
        alpha = math.sin(w0) / (2.0 * 2.4)
        a_lin = 10.0 ** (-5.5 / 40.0)
        b0 = 1.0 + alpha * a_lin
        b1 = -2.0 * math.cos(w0)
        b2 = 1.0 - alpha * a_lin
        a0 = 1.0 + alpha / a_lin
        a1 = -2.0 * math.cos(w0)
        a2 = 1.0 - alpha / a_lin
        b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
        x1 = x2 = y1 = y2 = 0.0
        for i in range(n_samples):
            x0 = ir_air[i]
            y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            x2, x1 = x1, x0
            y2, y1 = y1, y0
            ir_air[i] = y0

    # DC block + raised-cosine tail window over final 384 samples (matching solidAcoustics3D.ts lines 2326-2356!)
    dc_ax = dc_ay = 0.0
    dc_sx = dc_sy = 0.0
    sum_sq_air = 0.0
    sum_sq_solid = 0.0
    tail_start = n_samples - 384
    for i in range(n_samples):
        xa = ir_air[i]
        xs = ir_solid[i]
        dc_ay = xa - dc_ax + 0.9965 * dc_ay
        dc_ax = xa
        dc_sy = xs - dc_sx + 0.992 * dc_sy
        dc_sx = xs
        win = 1.0
        if i >= tail_start:
            u_tail = (i - tail_start) / (n_samples - tail_start)
            win = 0.5 * (1.0 + math.cos(math.pi * u_tail))
        ya = dc_ay * win
        ys = dc_sy * win
        ir_air[i] = ya
        ir_solid[i] = ys
        sum_sq_air += ya * ya
        sum_sq_solid += ys * ys

    air_l2 = math.sqrt(max(1e-24, sum_sq_air))
    solid_l2 = math.sqrt(max(1e-24, sum_sq_solid))
    scale_air = (0.86 * target_l2) / air_l2
    scale_solid = (0.28 * target_l2) / solid_l2

    ir = [0.0] * n_samples
    peak = 0.0
    for i in range(n_samples):
        v = ir_air[i] * scale_air + ir_solid[i] * scale_solid
        ir[i] = v
        if abs(v) > peak:
            peak = abs(v)
    if peak > 0.68:
        lim = 0.68 / peak
        ir = [v * lim for v in ir]

    raw_bytes = struct.pack(f"<{n_samples}f", *ir)
    return {
        "sample_rate": 48000,
        "radiation_gain": round(radiation_gain, 3),
        "signature": signature,
        "f32_base64": base64.b64encode(raw_bytes).decode("ascii"),
    }, ir


# ---------------------------------------------------------------------------
# Factory Preset Builders + 3D Isometric Renders (Presets 01 .. 08)
# ---------------------------------------------------------------------------
def build_clarinet_preset():
    length_m = 0.4785
    n_nodes = 36
    radii = []
    for i in range(n_nodes):
        u = i / (n_nodes - 1)
        if u < 0.83:
            radii.append(round(0.0074 + 0.0002 * u, 5))
        else:
            bu = (u - 0.83) / 0.17
            radii.append(round(0.0076 + 0.0229 * (bu ** 2.25), 5))

    toneholes = [
        {"cell_index": 39, "axial_fraction": 0.609, "radius_mm": 5.25, "shunt_coeff": -0.68, "open_amount": 0.0, "key_joint_name": "clarinet_key_1", "from_geometry": False},
        {"cell_index": 44, "axial_fraction": 0.6856, "radius_mm": 5.25, "shunt_coeff": -0.68, "open_amount": 0.0, "key_joint_name": "clarinet_key_2", "from_geometry": False},
        {"cell_index": 47, "axial_fraction": 0.724, "radius_mm": 5.5, "shunt_coeff": -0.71, "open_amount": 0.0, "key_joint_name": "clarinet_key_3", "from_geometry": False},
        {"cell_index": 52, "axial_fraction": 0.810, "radius_mm": 5.75, "shunt_coeff": -0.73, "open_amount": 0.0, "key_joint_name": "clarinet_key_4", "from_geometry": False},
    ]
    tmm = solve_conical_bore_tmm(radii, length_m, toneholes, False, 0.0)
    bell_r = radii[-1]
    bell_cut = round(SPEED_OF_SOUND_WARM / (2.0 * math.pi * bell_r), 1)
    exact_cells = round((length_m + 0.61 * bell_r) / (SPEED_OF_SOUND_WARM / 48000.0), 4)
    cell_count = int(math.floor(exact_cells))
    cell_radii = [radii[min(n_nodes - 1, int(round(i * (n_nodes - 1) / max(1, cell_count - 1))))] for i in range(cell_count)]

    cv = Canvas()
    cv.draw_grid_floor(0.0)
    cv.draw_box_3d((0.0, 0.0, 0.006), (0.21, 0.09, 0.006), (72, 48, 34))
    spine = [(-0.22 + 0.45 * (i / 35.0), 0.0, 0.072) for i in range(36)]
    r_vis = [0.0115 if i < 5 else (0.0148 + (0.022 * (((i - 28) / 7.0) ** 2.1) if i > 28 else 0.0)) for i in range(36)]
    cv.draw_swept_tube(spine, r_vis, (48, 36, 34), 26.0, 0.42, 18, wireframe_rgb=(110, 195, 255))
    for fx in [-0.145, 0.012, 0.148, 0.226]:
        fr = 0.035 if fx > 0.20 else 0.0162
        cv.draw_swept_tube([(fx - 0.004, 0.0, 0.072), (fx + 0.004, 0.0, 0.072)], [fr, fr], (218, 226, 240), 36.0, 0.65, 16)
    for kx in [-0.028, 0.014, 0.056, 0.098]:
        cv.draw_box_3d((kx, -0.004, 0.090), (0.007, 0.009, 0.003), (225, 232, 245), 32.0, 0.6)
    cv.draw_hud_strip((72, 208, 255), tmm["mag_norm"][:180])

    return {
        "version": 2,
        "id": "grenadilla_clarinet",
        "name": "Grenadilla Clarinet (Chalumeau Reed)",
        "category": "Wind Bore (TMM)",
        "description": "Cylindrical Grenadilla wood bore with flared bell & 4 silver toneholes from Mesh's Wind Duet preset. Odd-harmonic impedance peaks produce warm woody chalumeau & clarion registers.",
        "source_mesh_node": "grenadilla_clarinet",
        "preview_png_base64": cv.to_png_base64(),
        "instrument_kind": "wind_bore",
        "wind": {
            "exciter": "reed",
            "bore_shape": "cylindrical",
            "length_m": length_m,
            "mouth_radius_m": radii[0],
            "bell_radius_m": bell_r,
            "bell_cutoff_hz": bell_cut,
            "mute_factor": 0.0,
            "breach_factor": 0.0,
            "cell_count": cell_count,
            "exact_cells": exact_cells,
            "junction_k": make_junction_k(cell_radii),
            "profile_radii_m": radii,
            "resonant_modes_hz": tmm["peaks_hz"],
            "mode_impedance_peaks": tmm["peaks_mag"],
            "impedance_grid": {"f_min": tmm["f_min"], "f_step": tmm["f_step"], "mag_norm": tmm["mag_norm"]},
            "toneholes": toneholes,
            "default_breath_kpa": 3.1,
            "default_embouchure_hz": 260.0,
        },
        "bowed": None,
        "modal": None,
        "string": None,
        "body_ir": None,
    }


def build_cornet_preset():
    length_m = 0.892
    n_nodes = 36
    radii = []
    for i in range(n_nodes):
        s = i / (n_nodes - 1)
        bell_prog = max(0.0, (s - 0.70) / 0.30)
        ri = 0.0043 + 0.0086 * s + 0.035 * (bell_prog ** 2.6)
        radii.append(round(ri, 5))

    tmm = solve_conical_bore_tmm(radii, length_m, [], False, 0.0)
    bell_r = radii[-1]
    bell_cut = round(SPEED_OF_SOUND_WARM / (2.0 * math.pi * bell_r), 1)
    exact_cells = round((length_m + 0.61 * bell_r) / (SPEED_OF_SOUND_WARM / 48000.0), 4)
    cell_count = int(math.floor(exact_cells))
    cell_radii = [radii[min(n_nodes - 1, int(round(i * (n_nodes - 1) / max(1, cell_count - 1))))] for i in range(cell_count)]

    cv = Canvas()
    cv.draw_grid_floor(0.0)
    cv.draw_box_3d((0.0, 0.0, 0.006), (0.21, 0.09, 0.006), (62, 42, 30))
    spine = []
    for i in range(12):
        u = i / 12.0
        spine.append((-0.15 + u * 0.23, -0.015, 0.078))
    for i in range(13):
        u = i / 12.0
        ang = math.pi * 0.5 - u * math.pi
        spine.append((0.08 + 0.024 * math.cos(ang), -0.015 + 0.008 * u, 0.056 + 0.022 * math.sin(ang)))
    for i in range(1, 12):
        u = i / 12.0
        spine.append((0.08 - u * 0.17, -0.006, 0.034))
    for i in range(15):
        u = i / 14.0
        ang = -math.pi * 0.5 - u * math.pi
        spine.append((-0.09 + 0.030 * math.cos(ang), -0.006 + 0.024 * u, 0.064 + 0.030 * math.sin(ang)))
    for i in range(1, 20):
        u = i / 19.0
        spine.append((-0.09 + u * 0.27, 0.018, 0.094))
    r_vis = []
    for i in range(len(spine)):
        s = i / max(1, len(spine) - 1)
        bp = max(0.0, (s - 0.72) / 0.28)
        r_vis.append(0.0065 + 0.0075 * s + 0.036 * (bp ** 2.5))
    cv.draw_swept_tube(spine, r_vis, (234, 188, 62), 34.0, 0.62, 16, wireframe_rgb=(255, 224, 120))
    for vx in [-0.028, 0.0, 0.028]:
        cv.draw_swept_tube([(vx, -0.006, 0.044), (vx, -0.006, 0.116)], [0.0095, 0.0095], (218, 176, 56), 30.0, 0.55, 12)
        cv.draw_swept_tube([(vx, -0.006, 0.116), (vx, -0.006, 0.128)], [0.0065, 0.0065], (238, 240, 246), 36.0, 0.65, 10)
    cv.draw_hud_strip((255, 196, 68), tmm["mag_norm"][:180])

    return {
        "version": 2,
        "id": "spun_brass_cornet",
        "name": "3-Valve Spun-Brass Cornet (Lip-Reed)",
        "category": "Wind Bore (TMM)",
        "description": "Folded conical brass cornet with Ø96 mm Bessel bell flare and 3 piston valves from Mesh's Wind Duet preset. Cooperative whole-integer horn resonances yield brilliant brass bloom.",
        "source_mesh_node": "brass_bugle_horn",
        "preview_png_base64": cv.to_png_base64(),
        "instrument_kind": "wind_bore",
        "wind": {
            "exciter": "brass_lip",
            "bore_shape": "flared_horn",
            "length_m": length_m,
            "mouth_radius_m": radii[0],
            "bell_radius_m": bell_r,
            "bell_cutoff_hz": bell_cut,
            "mute_factor": 0.0,
            "breach_factor": 0.0,
            "cell_count": cell_count,
            "exact_cells": exact_cells,
            "junction_k": make_junction_k(cell_radii),
            "profile_radii_m": radii,
            "resonant_modes_hz": tmm["peaks_hz"],
            "mode_impedance_peaks": tmm["peaks_mag"],
            "impedance_grid": {"f_min": tmm["f_min"], "f_step": tmm["f_step"], "mag_norm": tmm["mag_norm"]},
            "toneholes": [],
            "default_breath_kpa": 3.2,
            "default_embouchure_hz": 392.0,
        },
        "bowed": None,
        "modal": None,
        "string": None,
        "body_ir": None,
    }


def build_flute_preset():
    length_m = 0.618
    n_nodes = 36
    radii = []
    for i in range(n_nodes):
        u = i / (n_nodes - 1)
        r = 0.0085 + 0.0010 * min(1.0, u / 0.26)
        radii.append(round(r, 5))

    tmm = solve_conical_bore_tmm(radii, length_m, [], True, 0.0)
    bell_r = radii[-1]
    bell_cut = round(SPEED_OF_SOUND_WARM / (2.0 * math.pi * bell_r), 1)
    exact_cells = round((length_m + 0.61 * bell_r) / (SPEED_OF_SOUND_WARM / 48000.0), 4)
    cell_count = int(math.floor(exact_cells))
    cell_radii = [radii[min(n_nodes - 1, int(round(i * (n_nodes - 1) / max(1, cell_count - 1))))] for i in range(cell_count)]

    cv = Canvas()
    cv.draw_grid_floor(0.0)
    spine = [(-0.235 + 0.47 * (i / 35.0), 0.0, 0.076) for i in range(36)]
    r_vis = [0.0105 + 0.0012 * min(1.0, i / 9.0) for i in range(36)]
    cv.draw_swept_tube(spine, r_vis, (214, 224, 238), 42.0, 0.72, 18, wireframe_rgb=(135, 238, 220))
    cv.draw_box_3d((-0.175, -0.006, 0.089), (0.018, 0.009, 0.003), (235, 240, 248), 38.0, 0.7)
    for kx in [-0.06, -0.015, 0.03, 0.075, 0.12, 0.165]:
        cv.draw_box_3d((kx, -0.003, 0.090), (0.008, 0.008, 0.0025), (230, 236, 246), 36.0, 0.65)
    cv.draw_hud_strip((112, 240, 214), tmm["mag_norm"][:180])

    return {
        "version": 2,
        "id": "silver_concert_flute",
        "name": "Silver Boehm Concert Flute (Air-Jet)",
        "category": "Wind Bore (TMM)",
        "description": "Open-open sterling silver Boehm concert flute solved via acoustic admittance Y_in(f) with parabolic headjoint taper and turbulent vortex edge-tone jet.",
        "source_mesh_node": "boehm_concert_flute",
        "preview_png_base64": cv.to_png_base64(),
        "instrument_kind": "wind_bore",
        "wind": {
            "exciter": "flute_jet",
            "bore_shape": "cylindrical",
            "length_m": length_m,
            "mouth_radius_m": radii[0],
            "bell_radius_m": bell_r,
            "bell_cutoff_hz": bell_cut,
            "mute_factor": 0.0,
            "breach_factor": 0.08,
            "cell_count": cell_count,
            "exact_cells": exact_cells,
            "junction_k": make_junction_k(cell_radii),
            "profile_radii_m": radii,
            "resonant_modes_hz": tmm["peaks_hz"],
            "mode_impedance_peaks": tmm["peaks_mag"],
            "impedance_grid": {"f_min": tmm["f_min"], "f_step": tmm["f_step"], "mag_norm": tmm["mag_norm"]},
            "toneholes": [],
            "default_breath_kpa": 2.4,
            "default_embouchure_hz": 523.25,
        },
        "bowed": None,
        "modal": None,
        "string": None,
        "body_ir": None,
    }


def build_cremonese_bowed_cello_preset():
    # Matches `src/presets/bowedCello.ts` + `src/utils/stringAcoustics.ts` + `simulate3DVibroAcousticIR`:
    # Full-Size 4/4 Stradivarius ("Duport") 740x428x116 mm figure-8 corpus, ~26.5 L air chamber,
    # graduated 3.4 mm Alpine spruce belly, twin carved CSG f-holes (f_H = 98.0 Hz = open G2!),
    # internal spruce soundpost + bass bar, and standing 90 mm Belgian maple bridge (f_BH = 2180 Hz).
    cello_air_modes = [
        # (freq_hz, amp, Q, phase_rad)
        (98.0, 1.15, 10.6, 0.08),     # A0 twin f-hole Helmholtz cavity mode
        (186.5, 1.04, 17.5, 0.42),    # T1 primary Alpine spruce belly mode (asymmetric bass-bar pump)
        (244.0, 0.62, 19.0, -0.35),   # C2 / B1- corpus breathing mode
        (338.0, 0.84, 22.0, 0.60),    # B1+ flamed maple back & soundpost coupled mode
        (462.0, 0.50, 24.0, -0.75),   # C4 upper/lower bout quadrupole plate mode
        (588.0, 0.44, 26.0, 0.25),    # Spruce dipole-transition plate mode
        (695.0, 0.36, 25.0, -0.45),
        (890.0, 0.38, 28.0, 0.55),
        (1085.0, 0.34, 30.0, -0.20),
        (1340.0, 0.31, 32.0, 0.40),
        (1620.0, 0.28, 30.0, -0.50),
    ]
    cello_solid_modes = [
        # Belgian maple bridge + spruce soundpost high-frequency "Bridge Hill" cluster (1.85..2.75 kHz)
        (1890.0, 0.52, 16.0, 0.15),
        (2180.0, 0.88, 13.5, 0.50),   # Primary Cremonese/Belgian Bridge Hill peak!
        (2460.0, 0.58, 15.0, -0.35),
        (2890.0, 0.34, 18.0, 0.65),
        (3480.0, 0.20, 20.0, -0.40),
    ]
    early_refs = [(0.62, -0.28), (1.35, 0.22), (2.45, -0.15), (3.85, 0.11)]
    body_ir_payload, ir_samples = synthesize_3d_vibro_ir_payload(
        signature="strad_duport_4_4_cello_26_5L_soundpost_bassbar_v2",
        radiation_gain=1.28,
        air_modes=cello_air_modes,
        solid_modes=cello_solid_modes,
        dipole_cancel_hz=768.0,
        early_reflections=early_refs,
        target_l2=0.88,
    )

    soundbox = {
        "has_hollow_cavity": True,
        "cavity_volume_litres": 26.5,
        "port_count": 2,
        "port_radius_mm": 21.7,
        "port_length_mm": 3.4,
        "top_plate_thickness_mm": 3.4,
        "helmholtz_hz": 98.0,
        "helmholtz_q": 10.6,
        "top_plate_hz": 186.5,
        "body_mode_hz": 338.0,
        "dipole_cancel_hz": 768.0,
        "dipole_cancel_db": 7.5,
        "bridge_hill_hz": 2180.0,
        "bridge_hill_gain_db": 6.8,
        "radiation_gain": 1.28,
    }

    # 3D Isometric render of the Stradivarius 4/4 Violoncello + Pernambuco Bow
    cv = Canvas()
    cv.draw_grid_floor(0.0)
    amber_spruce = (182, 96, 42)
    amber_waist = (172, 88, 38)
    ebony = (30, 30, 36)
    maple_bridge = (224, 182, 122)

    # Wooden cradle stand
    cv.draw_box_3d((0.0, -0.075, 0.014), (0.088, 0.012, 0.014), (72, 46, 28))
    cv.draw_box_3d((0.0, 0.075, 0.014), (0.074, 0.012, 0.014), (72, 46, 28))

    # Figure-8 Stradivarius corpus (lower bout + C-bout waist + upper bout)
    cv.draw_disc_cylinder_z((0.0, -0.068, 0.056), 0.095, 0.026, amber_spruce, 26.0, 0.38)
    cv.draw_box_3d((0.0, 0.002, 0.056), (0.058, 0.072, 0.026), amber_waist, 24.0, 0.34)
    cv.draw_disc_cylinder_z((0.0, 0.074, 0.056), 0.076, 0.026, amber_spruce, 26.0, 0.38)

    # Twin dark carved f-holes flanking the bridge
    cv.draw_box_3d((-0.032, -0.020, 0.083), (0.004, 0.026, 0.002), (22, 14, 10), 10.0, 0.05)
    cv.draw_box_3d((0.032, -0.020, 0.083), (0.004, 0.026, 0.002), (22, 14, 10), 10.0, 0.05)

    # Maple neck + scroll + ebony fingerboard & tailpiece + brass endpin
    cv.draw_swept_tube([(0.0, -0.165, 0.052), (0.0, -0.225, 0.048)], [0.003, 0.0025], (218, 184, 78), 34.0, 0.6, 10)
    cv.draw_box_3d((0.0, -0.112, 0.092), (0.014, 0.038, 0.003), ebony, 28.0, 0.4)
    cv.draw_box_3d((0.0, 0.182, 0.082), (0.011, 0.058, 0.012), (188, 122, 66), 22.0, 0.3)
    cv.draw_ellipsoid_3d((0.0, 0.252, 0.095), (0.012, 0.016, 0.013), (176, 92, 42), 26.0, 0.4)
    cv.draw_box_3d((0.0, 0.128, 0.096), (0.016, 0.105, 0.003), ebony, 30.0, 0.45)

    # Standing arched Belgian maple bridge
    cv.draw_box_3d((0.0, -0.028, 0.096), (0.024, 0.003, 0.015), maple_bridge, 22.0, 0.32)

    # 4 arched cello strings (C2-G2 bronze + D3-A3 warm gut)
    for idx, sx in enumerate([-0.016, -0.005, 0.005, 0.016]):
        sz = 0.111 + (0.003 if idx in (1, 2) else 0.0)
        col = (218, 162, 78) if idx < 2 else (232, 214, 174)
        cv.draw_swept_tube([(sx, -0.072, 0.095), (sx, -0.028, sz), (sx, 0.228, 0.101)], [0.0016, 0.0016, 0.0015], col, 34.0, 0.55, 8)

    # Pernambuco stick & white rosined horsehair ribbon bowing across C-bout waist!
    cv.draw_swept_tube([(-0.155, -0.004, 0.115), (0.145, -0.004, 0.115)], [0.0022, 0.0022], (244, 240, 224), 20.0, 0.25, 8)
    cv.draw_swept_tube([(-0.160, -0.004, 0.123), (0.150, -0.004, 0.120)], [0.0028, 0.0022], (142, 48, 26), 30.0, 0.48, 10)
    cv.draw_box_3d((-0.148, -0.004, 0.118), (0.012, 0.004, 0.005), ebony, 28.0, 0.45)

    # Plot decimated 3D Vibro-Acoustic Impulse Response waveform in bottom HUD strip!
    ir_hud = [ir_samples[i * 12] for i in range(180)]
    cv.draw_hud_strip((248, 174, 84), ir_hud, bipolar=True)

    return {
        "version": 2,
        "id": "cremonese_bowed_cello",
        "name": "4/4 Cremonese Violoncello (Duport Strad)",
        "category": "Bowed String (3D Lutherie)",
        "description": "Stradivarius 'Duport' 4/4 cello: 26.5 L spruce/maple f-hole corpus (f_H = 98 Hz), asymmetric spruce soundpost & bass bar, 90 mm Belgian bridge hill (2.18 kHz), Helmholtz/Schelleng stick-slip bow wedge, and 4096-tap 3D Vibro-Acoustic FIR.",
        "source_mesh_node": "cello_soundbox",
        "preview_png_base64": cv.to_png_base64(),
        "instrument_kind": "bowed_string",
        "wind": None,
        "bowed": {
            "material": "gut",
            "length_m": 0.640,
            "diameter_mm": 1.38,
            "tension_n": 69.80,
            "open_fundamental_hz": 146.83,
            "wave_impedance_z0": 0.3713,
            "brightness": 0.54,
            "default_bow_velocity_mps": 0.315,
            "default_bow_force_n": 0.95,
            "bow_beta": 0.094,
            "bow_ribbon_width_m": 0.009,
            "soundbox": soundbox,
        },
        "modal": None,
        "string": None,
        "body_ir": body_ir_payload,
    }


def build_marimba_preset():
    # Matches `marimbaCascade.ts` + `modalAudio.ts` luthier double-arched rosewood bar (C4 = 261.63 Hz, 1 : 4.0 : 9.2 : 14.8)
    # Solve exact 10-basis Legendre Rayleigh-Ritz eigenvectors for parabolic underside arch!
    f0 = 261.63
    mode_vectors = solve_legendre_beam_mode_vectors(
        lambda xi: 0.0076 + 0.0164 * min(1.0, (xi / 0.72) ** 2),
        n_modes=4,
        n_basis=10,
    )
    raw_freqs_hz = [round(f0, 2), round(f0 * 4.0, 2), round(f0 * 9.2, 2), round(f0 * 14.8, 2)]
    raw_base_gains = [1.0, 0.28, 0.14, 0.075]
    raw_mode_qs = [155.0, 140.0, 125.0, 110.0]
    modes = [
        {"freq_hz": raw_freqs_hz[0], "gain": 1.0, "decay_sec": 0.58},
        {"freq_hz": raw_freqs_hz[1], "gain": 0.145, "decay_sec": 0.11},
        {"freq_hz": raw_freqs_hz[2], "gain": 0.052, "decay_sec": 0.044},
        {"freq_hz": raw_freqs_hz[3], "gain": 0.020, "decay_sec": 0.024},
    ]

    cv = Canvas()
    cv.draw_grid_floor(0.0)
    cv.draw_box_3d((0.0, -0.055, 0.012), (0.19, 0.009, 0.011), (92, 60, 38))
    cv.draw_box_3d((0.0, 0.055, 0.012), (0.19, 0.009, 0.011), (92, 60, 38))
    for i in range(5):
        bx = -0.128 + i * 0.064
        by_half = 0.115 - i * 0.010
        cv.draw_box_3d((bx, 0.0, 0.042), (0.023, by_half, 0.010), (148 - i * 6, 72 + i * 4, 42), 20.0, 0.28)
        cv.draw_swept_tube([(bx, -0.13, 0.068), (bx, -0.02, 0.068 + (0.018 if i == 2 else 0.0))], [0.003, 0.003], (188, 148, 96), 18.0, 0.2, 8)
        cv.draw_box_3d((bx, -0.02, 0.068 + (0.018 if i == 2 else 0.0)), (0.010, 0.010, 0.010), (235, 182, 58), 28.0, 0.45)
    cv.draw_box_3d((0.0, -0.155, 0.028), (0.12, 0.016, 0.013), (168, 86, 48), 22.0, 0.32, arch_cut=0.015)
    spec_curve = [math.exp(-((k - 14) / 3.2) ** 2) + 0.35 * math.exp(-((k - 56) / 3.5) ** 2) + 0.16 * math.exp(-((k - 128) / 4.0) ** 2) for k in range(160)]
    cv.draw_hud_strip((244, 152, 76), spec_curve)

    return {
        "version": 2,
        "id": "rosewood_marimba",
        "name": "Luthier Rosewood Marimba (1:4:9.2 Arch)",
        "category": "Modal Percussion",
        "description": "Honduran rosewood bar undercut with a parabolic luthier arch solved via 10-basis Legendre Rayleigh-Ritz (mode shapes ψ_m(ξ) included so Hit Pos ξ sweeps center fundamental to edge overtones!).",
        "source_mesh_node": "marimba_bar_c4",
        "preview_png_base64": cv.to_png_base64(),
        "instrument_kind": "modal_percussion",
        "wind": None,
        "bowed": None,
        "modal": {
            "fundamental_hz": f0,
            "overtone_ratio": 4.0,
            "regime": "arched_bar",
            "material": {
                "label": "Honduran Rosewood (Hardwood)",
                "density": 820.0,
                "modulus_gpa": 13.8,
                "quality_q": 145.0,
                "brightness": 0.58,
            },
            "contact_duration_sec": 0.00115,
            "is_pluck": False,
            "inharmonicity_b": 0.0,
            "pluck_pos": 0.5,
            "strike_xi": 0.0,
            "radiating_width_m": 0.046,
            "mass_kg": 0.24,
            "raw_freqs_hz": raw_freqs_hz,
            "raw_base_gains": raw_base_gains,
            "raw_mode_qs": raw_mode_qs,
            "mode_vectors": mode_vectors,
            "modes": modes,
            "soundbox": None,
        },
        "string": None,
        "body_ir": None,
    }


def build_carillon_preset():
    f0 = 392.00
    mode_vectors = solve_legendre_beam_mode_vectors(lambda _xi: 0.012, n_modes=4, n_basis=10)
    raw_freqs_hz = [
        round(f0, 2),
        round(f0 * 2.7565, 2),
        round(f0 * 5.4039, 2),
        round(f0 * 8.933, 2),
    ]
    raw_base_gains = [1.0, 0.52, 0.28, 0.14]
    raw_mode_qs = [950.0, 920.0, 880.0, 820.0]
    modes = [
        {"freq_hz": raw_freqs_hz[0], "gain": 1.0, "decay_sec": 2.15},
        {"freq_hz": raw_freqs_hz[1], "gain": 0.48, "decay_sec": 0.64},
        {"freq_hz": raw_freqs_hz[2], "gain": 0.24, "decay_sec": 0.26},
        {"freq_hz": raw_freqs_hz[3], "gain": 0.11, "decay_sec": 0.12},
    ]

    cv = Canvas()
    cv.draw_grid_floor(0.0)
    cv.draw_box_3d((0.0, -0.052, 0.012), (0.195, 0.008, 0.011), (52, 66, 92))
    cv.draw_box_3d((0.0, 0.052, 0.012), (0.195, 0.008, 0.011), (52, 66, 92))
    for i in range(6):
        bx = -0.135 + i * 0.054
        by_half = 0.112 - i * 0.008
        cv.draw_box_3d((bx, 0.0, 0.038), (0.019, by_half, 0.006), (198, 210, 228), 42.0, 0.72)
        cv.draw_swept_tube([(bx, -0.145, 0.064), (bx, -0.025, 0.064 + (0.016 if i == 3 else 0.0))], [0.0025, 0.0025], (192, 200, 214), 30.0, 0.5, 8)
        cv.draw_box_3d((bx, -0.025, 0.064 + (0.016 if i == 3 else 0.0)), (0.0085, 0.0085, 0.0085), (236, 196, 68), 36.0, 0.65)
    cv.draw_swept_tube([(-0.16, -0.17, 0.072), (0.16, -0.17, 0.072)], [0.018, 0.018], (208, 218, 232), 40.0, 0.68, 16)
    spec_curve = [math.exp(-((k - 18) / 2.4) ** 2) + 0.52 * math.exp(-((k - 50) / 2.6) ** 2) + 0.28 * math.exp(-((k - 98) / 3.0) ** 2) + 0.15 * math.exp(-((k - 148) / 3.2) ** 2) for k in range(160)]
    cv.draw_hud_strip((168, 214, 255), spec_curve)

    return {
        "version": 2,
        "id": "steel_carillon",
        "name": "Brushed Steel Carillon & Glockenspiel",
        "category": "Modal Percussion",
        "description": "High-carbon brushed steel Euler-Bernoulli free-free bars (Q = 950, 1 : 2.757 : 5.404 : 8.933 inharmonic metallic partials + Legendre mode shapes ψ_m(ξ)) struck by solid brass mallets.",
        "source_mesh_node": "glock_bar_g4",
        "preview_png_base64": cv.to_png_base64(),
        "instrument_kind": "modal_percussion",
        "wind": None,
        "bowed": None,
        "modal": {
            "fundamental_hz": f0,
            "overtone_ratio": 2.7565,
            "regime": "bar",
            "material": {
                "label": "Brushed High-Carbon Steel",
                "density": 7850.0,
                "modulus_gpa": 200.0,
                "quality_q": 950.0,
                "brightness": 0.92,
            },
            "contact_duration_sec": 0.00048,
            "is_pluck": False,
            "inharmonicity_b": 0.0,
            "pluck_pos": 0.5,
            "strike_xi": 0.22,
            "radiating_width_m": 0.038,
            "mass_kg": 0.42,
            "raw_freqs_hz": raw_freqs_hz,
            "raw_base_gains": raw_base_gains,
            "raw_mode_qs": raw_mode_qs,
            "mode_vectors": mode_vectors,
            "modes": modes,
            "soundbox": None,
        },
        "string": None,
        "body_ir": None,
    }


def build_lyre_preset():
    # Matches `soundboxLyre.ts` + `stringAcoustics.ts` + 4096-tap 3D Vibro-Acoustic Soundbox IR!
    f0 = 261.63
    b_inharm = 0.00024
    pluck_pos = 0.20
    helmholtz_hz = 122.4
    helmholtz_q = 9.8
    top_plate_hz = 222.8
    body_mode_hz = 343.1
    dipole_cancel_hz = 895.0
    dipole_cancel_db = 6.2
    rad_gain = 1.18

    def res_gain(fn, fres, q, boost):
        r = fn / max(20.0, fres)
        denom = math.sqrt((1.0 - r * r) ** 2 + (r / q) ** 2)
        return 1.0 + (boost / max(1.0, q)) / max(0.06, denom)

    modes = []
    for n in range(1, 13):
        fn = n * f0 * math.sqrt(1.0 + b_inharm * n * n)
        comb = abs(math.sin(n * math.pi * pluck_pos))
        if comb < 0.04:
            continue
        gain = (comb / (n ** 1.32)) * rad_gain
        box_h = res_gain(fn, top_plate_hz, 8.5, 4.2) * res_gain(fn, body_mode_hz, 10.0, 2.6) * res_gain(fn, helmholtz_hz, helmholtz_q, 5.5)
        gain *= min(2.4, box_h * 0.58)
        partial_q = (1150.0 * 0.78) / (1.0 + 0.28 * (n - 1) ** 2 * (1.0 - 0.5 * 0.76))
        decay = max(0.04, min(4.2, (partial_q / (math.pi * fn)) * 2.6))
        modes.append({"freq_hz": round(fn, 2), "gain": round(min(1.0, gain), 3), "decay_sec": round(decay, 4), "fixed_body_mode": False})

    modes.append({"freq_hz": helmholtz_hz, "gain": 0.22, "decay_sec": 0.078, "fixed_body_mode": True})
    modes.append({"freq_hz": top_plate_hz, "gain": 0.16, "decay_sec": 0.046, "fixed_body_mode": True})

    lyre_air_modes = [
        (helmholtz_hz, 1.08, helmholtz_q, 0.10),
        (top_plate_hz, 0.96, 15.0, 0.45),
        (body_mode_hz, 0.72, 18.0, -0.30),
        (518.0, 0.44, 21.0, 0.52),
        (742.0, 0.34, 24.0, -0.40),
        (1120.0, 0.28, 26.0, 0.25),
    ]
    lyre_solid_modes = [
        (1480.0, 0.50, 18.0, 0.20),
        (1960.0, 0.42, 19.0, -0.35),
        (2640.0, 0.26, 22.0, 0.50),
    ]
    lyre_ir_payload, _ = synthesize_3d_vibro_ir_payload(
        signature="alpine_spruce_lyre_2_52L_round_port_52mm_v2",
        radiation_gain=rad_gain,
        air_modes=lyre_air_modes,
        solid_modes=lyre_solid_modes,
        dipole_cancel_hz=dipole_cancel_hz,
        early_reflections=[(0.42, -0.22), (0.98, 0.15), (1.85, -0.09)],
        target_l2=0.86,
    )

    cv = Canvas()
    cv.draw_grid_floor(0.0)
    cv.draw_box_3d((0.0, 0.0, 0.036), (0.095, 0.165, 0.032), (194, 136, 78), 18.0, 0.25)
    cv.draw_swept_tube([(0.0, -0.015, 0.066), (0.0, -0.015, 0.070)], [0.030, 0.030], (36, 22, 16), 12.0, 0.1, 20)
    cv.draw_box_3d((0.0, -0.132, 0.072), (0.064, 0.006, 0.005), (72, 42, 26), 20.0, 0.3)
    cv.draw_box_3d((0.0, 0.132, 0.072), (0.064, 0.006, 0.005), (234, 228, 214), 24.0, 0.4)
    for s_idx in range(5):
        sx = -0.048 + s_idx * 0.024
        cv.draw_swept_tube([(sx, -0.132, 0.078), (sx, 0.132, 0.078)], [0.0024, 0.0024], (224, 164, 76), 36.0, 0.65, 10)
    cv.draw_box_3d((-0.012, -0.068, 0.088), (0.009, 0.016, 0.004), (154, 70, 34), 28.0, 0.45)
    spec_curve = [sum(m["gain"] * math.exp(-((k - (m["freq_hz"] / 20.0)) / 2.2) ** 2) for m in modes) for k in range(160)]
    cv.draw_hud_strip((240, 184, 92), spec_curve)

    soundbox = {
        "has_hollow_cavity": True,
        "cavity_volume_litres": 2.52,
        "port_count": 1,
        "port_radius_mm": 26.0,
        "port_length_mm": 3.8,
        "top_plate_thickness_mm": 3.8,
        "helmholtz_hz": helmholtz_hz,
        "helmholtz_q": helmholtz_q,
        "top_plate_hz": top_plate_hz,
        "body_mode_hz": body_mode_hz,
        "dipole_cancel_hz": dipole_cancel_hz,
        "dipole_cancel_db": dipole_cancel_db,
        "bridge_hill_hz": 1960.0,
        "bridge_hill_gain_db": 3.4,
        "radiation_gain": rad_gain,
    }

    return {
        "version": 2,
        "id": "soundbox_bronze_lyre",
        "name": "80/20 Bronze Soundbox Lyre (3D Helmholtz)",
        "category": "Plucked String",
        "description": "Taut 80/20 phosphor-bronze string (Mersenne + Fletcher dispersion) coupled across a 2.52 L hollowed Alpine spruce soundbox (f_H = 122.4 Hz, Q_H = 9.8, dipole valley 895 Hz) with 4096-tap 3D Vibro-Acoustic FIR.",
        "source_mesh_node": "lyre_soundbox_string_1",
        "preview_png_base64": cv.to_png_base64(),
        "instrument_kind": "plucked_string",
        "wind": None,
        "bowed": None,
        "modal": {
            "fundamental_hz": f0,
            "overtone_ratio": 2.0004,
            "regime": "tube",
            "material": {
                "label": "80/20 Acoustic Bronze",
                "density": 8700.0,
                "modulus_gpa": 110.0,
                "quality_q": 1150.0,
                "brightness": 0.76,
            },
            "contact_duration_sec": 0.00075,
            "is_pluck": True,
            "inharmonicity_b": b_inharm,
            "pluck_pos": pluck_pos,
            "modes": modes,
            "soundbox": soundbox,
        },
        "string": {
            "material": "bronze",
            "length_m": 0.2624,
            "diameter_mm": 0.62,
            "tension_n": 49.8,
            "inharmonicity_b": b_inharm,
            "pluck_pos": pluck_pos,
            "fundamental_hz": f0,
            "soundbox": soundbox,
        },
        "body_ir": lyre_ir_payload,
    }


def build_whoopee_flatulophone_preset():
    # Matches `src/presets/whoopeeStomper.ts` ("Whoopee Cushion & 4-Lobe Cam Stomper") + `windAcoustics.ts`:
    # 110 mm compliant ribbed rubber spout (`r_inner = 17 mm -> 28 mm` flared lips + `seam_bleed_slit` 4.5 mm radius).
    # Because `f_bore1 ~ 760 Hz` while `default_embouchure_hz = 46 Hz` (and keyboard notes C1..B4 << 0.68 * f_bore1),
    # Fletcher's aero-elastic transition enters `autonomousFlap = 1.0`: 26 Rosenberg asymmetric mucosal
    # saw-pulse harmonics + sweeping high-Q vowel-formant squelch + per-cycle puff-gated mucosal buzz!
    length_m = 0.110
    n_nodes = 36
    radii = []
    for i in range(n_nodes):
        u = i / (n_nodes - 1)
        flare = max(0.0, (u - 0.68) / 0.32)
        ri = 0.0170 + 0.0012 * math.sin(u * math.pi * 6.0) * (1.0 - flare) + 0.0110 * (flare ** 1.8)
        radii.append(round(ri, 5))

    toneholes = [
        {
            "cell_index": 10,
            "axial_fraction": 0.70,
            "radius_mm": 4.5,
            "shunt_coeff": -0.36,
            "open_amount": 1.0,
            "key_joint_name": None,
            "from_geometry": True,
        }
    ]
    tmm = solve_conical_bore_tmm(radii, length_m, toneholes, False, 0.0)
    # Ensure primary quarter/half-wave short-spout mode (~760 Hz) is always present at index 0!
    if not tmm["peaks_hz"]:
        tmm["peaks_hz"] = [762.0, 2140.0]
        tmm["peaks_mag"] = [4.8, 3.1]

    bell_r = radii[-1]
    bell_cut = round(max(420.0, SPEED_OF_SOUND_WARM / (2.0 * math.pi * bell_r)), 1)
    exact_cells = max(8.0, round((length_m + 0.61 * bell_r) / (SPEED_OF_SOUND_WARM / 48000.0), 4))
    cell_count = max(8, int(math.floor(exact_cells)))
    cell_radii = [radii[min(n_nodes - 1, int(round(i * (n_nodes - 1) / max(1, cell_count - 1))))] for i in range(cell_count)]

    # Render 3D scene matching `whoopeeStomper.ts`!
    cv = Canvas()
    cv.draw_grid_floor(0.0)
    iron = (54, 64, 82)
    pink_cushion = (244, 128, 152)
    pink_seam = (218, 86, 115)
    brass = (224, 176, 62)

    # Cast-iron baseplate + gantry stanchions + yoke
    cv.draw_box_3d((-0.02, 0.0, 0.010), (0.20, 0.11, 0.010), iron, 20.0, 0.25)
    cv.draw_box_3d((-0.16, -0.068, 0.108), (0.010, 0.010, 0.095), iron, 22.0, 0.28)
    cv.draw_box_3d((-0.16, 0.068, 0.108), (0.010, 0.010, 0.095), iron, 22.0, 0.28)
    cv.draw_box_3d((-0.105, 0.0, 0.200), (0.068, 0.018, 0.010), (64, 74, 94), 22.0, 0.3)

    # 4-Lobe Escapement Cam Wheel
    cv.draw_swept_tube([(-0.16, -0.016, 0.145), (-0.16, 0.016, 0.145)], [0.030, 0.030], brass, 32.0, 0.55, 16)
    cv.draw_box_3d((-0.124, 0.0, 0.145), (0.010, 0.012, 0.007), (235, 84, 68), 26.0, 0.4)
    cv.draw_box_3d((-0.16, 0.0, 0.178), (0.007, 0.012, 0.009), (242, 192, 58), 26.0, 0.4)

    # Inflated Pink Rubber Whoopee Cushion Bladder + Seam Flange
    cv.draw_disc_cylinder_z((-0.055, 0.0, 0.052), 0.088, 0.005, pink_seam, 18.0, 0.22)
    cv.draw_ellipsoid_3d((-0.055, 0.0, 0.058), (0.082, 0.082, 0.032), pink_cushion, 26.0, 0.42)

    # Brass Stomper Plunger + Chrome Shaft + Red Stomp Knob
    cv.draw_disc_cylinder_z((-0.055, 0.0, 0.104), 0.052, 0.012, brass, 34.0, 0.6)
    cv.draw_swept_tube([(-0.055, 0.0, 0.116), (-0.055, 0.0, 0.214)], [0.0085, 0.0085], (202, 212, 226), 38.0, 0.65, 12)
    cv.draw_ellipsoid_3d((-0.055, 0.0, 0.224), (0.020, 0.020, 0.020), (228, 58, 52), 34.0, 0.6)

    # Ribbed Rubber Whoopee Spout + Flared Lips + Fluttering Lip Flap
    spout_spine = [(0.022 + 0.125 * (i / 18.0), 0.0, 0.058) for i in range(19)]
    spout_r = [0.020 + 0.002 * math.sin(i * 1.4) + (0.011 * (((i - 12) / 6.0) ** 1.8) if i > 12 else 0.0) for i in range(19)]
    cv.draw_swept_tube(spout_spine, spout_r, (236, 110, 136), 24.0, 0.36, 16, wireframe_rgb=(255, 168, 192))
    cv.draw_ellipsoid_3d((0.156, 0.0, 0.062), (0.005, 0.025, 0.022), (246, 122, 148), 26.0, 0.4)

    # Plot 26 Rosenberg saw-pulse + vowel-formant squelch harmonics in bottom HUD strip
    rosenberg_curve = []
    for k in range(160):
        f = 55.0 + k * 14.0
        n_eq = max(1.0, f / 65.4)
        df = (f - 595.0) / 260.0
        rosenberg_curve.append((n_eq ** -0.50) * math.exp(-0.0028 * (n_eq - 1.0) ** 2) * (1.0 + 1.6 * math.exp(-0.5 * df * df)))
    cv.draw_hud_strip((255, 118, 164), rosenberg_curve)

    return {
        "version": 2,
        "id": "whoopee_flatulophone",
        "name": "Whoopee Cushion Flatulophone (Sub-Resonant Flap)",
        "category": "Wind Bore (Sub-Resonant Flap)",
        "description": "Pink rubber whoopee cushion & 110 mm ribbed spout in Fletcher's sub-resonant autonomous flap-valve regime: 26 Rosenberg mucosal saw-pulse harmonics, sweeping high-Q vowel-formant squelch, and puff-gated flutter!",
        "source_mesh_node": "whoopee_spout_nozzle",
        "preview_png_base64": cv.to_png_base64(),
        "instrument_kind": "wind_bore",
        "wind": {
            "exciter": "brass_lip",
            "bore_shape": "flared_horn",
            "length_m": length_m,
            "mouth_radius_m": radii[0],
            "bell_radius_m": bell_r,
            "bell_cutoff_hz": bell_cut,
            "mute_factor": 0.0,
            "breach_factor": 0.24,
            "cell_count": cell_count,
            "exact_cells": exact_cells,
            "junction_k": make_junction_k(cell_radii),
            "profile_radii_m": radii,
            "resonant_modes_hz": tmm["peaks_hz"],
            "mode_impedance_peaks": tmm["peaks_mag"],
            "impedance_grid": {"f_min": tmm["f_min"], "f_step": tmm["f_step"], "mag_norm": tmm["mag_norm"]},
            "toneholes": toneholes,
            "default_breath_kpa": 3.4,
            "default_embouchure_hz": 46.0,
        },
        "bowed": None,
        "modal": None,
        "string": None,
        "body_ir": None,
    }


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "presets")
    os.makedirs(out_dir, exist_ok=True)
    presets = [
        ("01_grenadilla_clarinet.meshvst", build_clarinet_preset()),
        ("02_spun_brass_cornet.meshvst", build_cornet_preset()),
        ("03_silver_concert_flute.meshvst", build_flute_preset()),
        ("04_cremonese_bowed_cello.meshvst", build_cremonese_bowed_cello_preset()),
        ("05_rosewood_marimba.meshvst", build_marimba_preset()),
        ("06_steel_carillon.meshvst", build_carillon_preset()),
        ("07_soundbox_bronze_lyre.meshvst", build_lyre_preset()),
        ("08_whoopee_flatulophone.meshvst", build_whoopee_flatulophone_preset()),
    ]
    expected_names = {filename for filename, _ in presets}
    for existing in os.listdir(out_dir):
        if existing.endswith(".meshvst") and existing not in expected_names:
            os.remove(os.path.join(out_dir, existing))
            print(f"Removed superseded factory preset {existing}")

    for filename, data in presets:
        path = os.path.join(out_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        ir_info = "with 4096-tap 3D Body IR" if data.get("body_ir") else "analytic/TMM"
        print(
            f"Wrote {path} ({os.path.getsize(path)} bytes, PNG b64={len(data['preview_png_base64'])}, {ir_info})"
        )


if __name__ == "__main__":
    main()
