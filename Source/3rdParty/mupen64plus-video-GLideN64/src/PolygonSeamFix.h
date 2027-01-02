#ifndef POLYGON_SEAM_FIX_H
#define POLYGON_SEAM_FIX_H

/*
 * Closes pinholes and thin slits between adjacent N64 polygons.
 *
 * The RDP draws a pixel of an anti-aliased surface when a triangle touches any
 * of its coverage subsamples, so tiny gaps between polygons (T-junctions, fixed
 * point rounding) are never visible. A PC GPU draws a pixel only when its center
 * is inside the triangle, so the background shows through those gaps.
 *
 * To compensate, every edge of an opaque triangle is pushed outwards by a
 * fraction of a native N64 pixel. The new vertices stay in the plane of the
 * original triangle and all attributes are extrapolated in clip space, so
 * perspective, depth and texturing of the original area do not change.
 */

#include <cmath>
#include "gSP.h"

namespace seamfix {

// Screen = (clip.xy / clip.w) * scale + trans, as in the triangle vertex shader.
struct Viewport {
	f32 scaleX, scaleY, transX, transY;
};

struct Vec3 { double x, y, w; };

inline Vec3 cross(const Vec3 & a, const Vec3 & b)
{
	return { a.y * b.w - a.w * b.y, a.w * b.x - a.x * b.w, a.x * b.y - a.y * b.x };
}

inline double dot(const Vec3 & a, const Vec3 & b)
{
	return a.x * b.x + a.y * b.y + a.w * b.w;
}

// _amount is the edge offset in native N64 pixels.
inline void dilateTriangle(SPVertex * _tri, const Viewport & _vp, f32 _amount)
{
	if (_vp.scaleX == 0.0f || _vp.scaleY == 0.0f)
		return;

	const SPVertex src[3] = { _tri[0], _tri[1], _tri[2] };

	// Vertices in homogeneous screen coordinates.
	Vec3 p[3];
	for (u32 i = 0; i < 3; ++i) {
		const SPVertex & v = src[i];
		if ((v.modify & MODIFY_XY) != 0)
			p[i] = { double(v.x) * v.w, double(v.y) * v.w, v.w };
		else
			p[i] = { double(v.x) * _vp.scaleX + double(_vp.transX) * v.w,
					 double(v.y) * _vp.scaleY + double(_vp.transY) * v.w,
					 v.w };
	}

	// Edge lines. line[i] is opposite to vertex i.
	const Vec3 line[3] = { cross(p[1], p[2]), cross(p[2], p[0]), cross(p[0], p[1]) };
	const double det = dot(line[0], p[0]);
	if (!(std::fabs(det) > 1e-6))
		return; // Degenerate triangle.
	const double side = det > 0.0 ? 1.0 : -1.0;

	Vec3 moved[3];
	for (u32 i = 0; i < 3; ++i) {
		const double length = std::sqrt(line[i].x * line[i].x + line[i].y * line[i].y);
		moved[i] = { line[i].x, line[i].y, line[i].w + side * _amount * length };
	}

	const double maxShift = 4.0 * _amount; // Limits spikes on sharp corners.

	for (u32 i = 0; i < 3; ++i) {
		// New corner is the intersection of two shifted edges.
		const Vec3 q = cross(moved[(i + 1) % 3], moved[(i + 2) % 3]);

		// Its weights relative to the original vertices in clip space.
		double k[3] = { dot(line[0], q), dot(line[1], q), dot(line[2], q) };
		const double sum = k[0] + k[1] + k[2];
		if (!(std::fabs(sum) > 1e-12))
			continue;
		for (double & value : k)
			value /= sum;

		double delta[3] = { k[0], k[1], k[2] };
		delta[i] -= 1.0;

		const double newW = k[0] * p[0].w + k[1] * p[1].w + k[2] * p[2].w;
		double factor = 1.0;
		if (p[i].w > 0.0 && newW > 0.0) {
			const double newX = (k[0] * p[0].x + k[1] * p[1].x + k[2] * p[2].x) / newW;
			const double newY = (k[0] * p[0].y + k[1] * p[1].y + k[2] * p[2].y) / newW;
			const double dx = newX - p[i].x / p[i].w;
			const double dy = newY - p[i].y / p[i].w;
			const double shift = std::sqrt(dx * dx + dy * dy);
			if (shift > maxShift)
				factor = maxShift / shift;
		} else if (std::fabs(delta[0]) + std::fabs(delta[1]) + std::fabs(delta[2]) > 0.5) {
			continue; // Vertex behind the camera and the corner is too far away.
		}

		for (u32 j = 0; j < 3; ++j)
			k[j] = delta[j] * factor + (j == i ? 1.0 : 0.0);

		auto mix = [&k](f32 a, f32 b, f32 c) {
			return static_cast<f32>(k[0] * a + k[1] * b + k[2] * c);
		};

		SPVertex & out = _tri[i];
#define SEAMFIX_MIX(field) out.field = mix(src[0].field, src[1].field, src[2].field)
		SEAMFIX_MIX(w);
		SEAMFIX_MIX(nx); SEAMFIX_MIX(ny); SEAMFIX_MIX(nz);
		SEAMFIX_MIX(r); SEAMFIX_MIX(g); SEAMFIX_MIX(b); SEAMFIX_MIX(a);
		SEAMFIX_MIX(flat_r); SEAMFIX_MIX(flat_g); SEAMFIX_MIX(flat_b); SEAMFIX_MIX(flat_a);
		SEAMFIX_MIX(s); SEAMFIX_MIX(t);
		SEAMFIX_MIX(bc0); SEAMFIX_MIX(bc1);
#undef SEAMFIX_MIX

		const double outX = k[0] * p[0].x + k[1] * p[1].x + k[2] * p[2].x;
		const double outY = k[0] * p[0].y + k[1] * p[1].y + k[2] * p[2].y;
		if ((src[i].modify & MODIFY_XY) != 0) {
			if (out.w != 0.0f) {
				out.x = static_cast<f32>(outX / out.w);
				out.y = static_cast<f32>(outY / out.w);
			}
		} else {
			out.x = static_cast<f32>((outX - double(_vp.transX) * out.w) / _vp.scaleX);
			out.y = static_cast<f32>((outY - double(_vp.transY) * out.w) / _vp.scaleY);
		}

		// With MODIFY_Z the vertex holds z/w instead of clip space z.
		auto clipZ = [](const SPVertex & v) {
			return (v.modify & MODIFY_Z) != 0 ? v.z * v.w : v.z;
		};
		const f32 z = mix(clipZ(src[0]), clipZ(src[1]), clipZ(src[2]));
		if ((src[i].modify & MODIFY_Z) == 0)
			out.z = z;
		else if (out.w != 0.0f)
			out.z = z / out.w;
	}
}

} // namespace seamfix

#endif // POLYGON_SEAM_FIX_H
