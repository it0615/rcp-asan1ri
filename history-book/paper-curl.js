'use strict';

// Project a bending sheet into a transparent, stage-sized canvas. The settled
// book and its stationary pages remain in the DOM underneath this surface.
window.createPaperCurl = function createPaperCurl(canvas, frontImage, backImage, vertical = false) {
  const ctx = canvas.getContext('2d');
  if (!ctx || !frontImage?.naturalWidth) return null;
  const paperColor = '#f4eee2';

  // Rotate the drawing axes clockwise around the canvas for top-bound paper.
  function setPageTransform(a, b, c, d, x, y, dprX, dprY) {
    if (vertical) ctx.setTransform(-dprY * b, dprX * a, -dprY * d, dprX * c, canvas.width - dprY * y, dprX * x);
    else ctx.setTransform(dprX * a, dprY * b, dprX * c, dprY * d, dprX * x, dprY * y);
  }

  function edgeNormal(a, b, sign) {
    const dx = b.x - a.x, dy = b.y - a.y;
    const length = Math.hypot(dx, dy) || 1;
    return [sign * dy / length, -sign * dx / length];
  }

  // Give neighboring textured triangles a subpixel overlap. Clamp the miter
  // at the silhouette, where an almost edge-on triangle can have a sharp tip.
  function expandedVertex(point, before, after, inset) {
    const scale = inset / Math.max(.03, 1 + before[0] * after[0] + before[1] * after[1]);
    const dx = (before[0] + after[0]) * scale, dy = (before[1] + after[1]) * scale;
    const cap = Math.min(1, inset * 2.4 / (Math.hypot(dx, dy) || 1));
    return [point.x + dx * cap, point.y + dy * cap];
  }

  function drawTriangle(a, b, c, direction, dprX, dprY, meshColumns) {
    const bx = b.x - a.x, by = b.y - a.y, cx = c.x - a.x, cy = c.y - a.y;
    const area = bx * cy - by * cx;
    if (Math.abs(area) < .12) return;
    const front = area * direction > 0;
    const texture = front ? frontImage : backImage;
    const naturalDirection = front === (direction > 0);
    const along = point => naturalDirection ? point.s : 1 - point.s;
    // Source coordinates undo the canvas rotation so calendar artwork stays upright.
    const u0 = vertical ? 1 - a.v : along(a);
    const u1 = vertical ? 1 - b.v : along(b);
    const u2 = vertical ? 1 - c.v : along(c);
    const v0 = vertical ? along(a) : a.v;
    const v1 = vertical ? along(b) : b.v;
    const v2 = vertical ? along(c) : c.v;
    const du1 = u1 - u0, du2 = u2 - u0, dv1 = v1 - v0, dv2 = v2 - v0;
    const determinant = du1 * dv2 - du2 * dv1;

    const sign = Math.sign(area);
    const ab = edgeNormal(a, b, sign), bc = edgeNormal(b, c, sign), ca = edgeNormal(c, a, sign);
    const overlap = .66 / Math.max(dprX, dprY);
    const pa = expandedVertex(a, ca, ab, overlap);
    const pb = expandedVertex(b, ab, bc, overlap);
    const pc = expandedVertex(c, bc, ca, overlap);
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(...pa); ctx.lineTo(...pb); ctx.lineTo(...pc); ctx.closePath();
    ctx.clip();

    if (texture?.naturalWidth) {
      const m11 = (bx * dv2 - cx * dv1) / determinant;
      const m21 = (cx * du1 - bx * du2) / determinant;
      const m12 = (by * dv2 - cy * dv1) / determinant;
      const m22 = (cy * du1 - by * du2) / determinant;
      const tx = a.x - m11 * u0 - m21 * v0;
      const ty = a.y - m12 * u0 - m22 * v0;
      setPageTransform(m11, m12, m21, m22, tx, ty, dprX, dprY);
      // Limit sampling to this small patch and a margin for the seam overlap.
      const uMargin = vertical ? .015 : .5 / meshColumns;
      const vMargin = vertical ? .5 / meshColumns : .015;
      const u = Math.max(0, Math.min(u0, u1, u2) - uMargin);
      const v = Math.max(0, Math.min(v0, v1, v2) - vMargin);
      const w = Math.min(1, Math.max(u0, u1, u2) + uMargin) - u;
      const h = Math.min(1, Math.max(v0, v1, v2) + vMargin) - v;
      ctx.drawImage(texture, u*texture.naturalWidth, v*texture.naturalHeight,
        w*texture.naturalWidth, h*texture.naturalHeight, u, v, w, h);
      setPageTransform(1, 0, 0, 1, 0, 0, dprX, dprY);
    } else {
      ctx.fillStyle = paperColor;
      ctx.fill();
    }
    // Interpolate the projected surface lighting from each vertex so adjacent
    // triangles meet at exactly the same light level across their shared edge.
    const strength = front === (direction > 0) ? .16 : .29;
    const la = a.shade * strength, lb = b.shade * strength, lc = c.shade * strength;
    const lo = Math.min(la, lb, lc), hi = Math.max(la, lb, lc);
    const ink = value => 'rgba(58,40,26,' + value + ')';
    if (hi - lo < .0005) {
      ctx.fillStyle = ink(la);
    } else {
      const gx = ((lb - la) * cy - (lc - la) * by) / area;
      const gy = (bx * (lc - la) - cx * (lb - la)) / area;
      const scale = 1 / (gx * gx + gy * gy);
      const gradient = ctx.createLinearGradient(
        a.x + gx * (lo-la) * scale, a.y + gy * (lo-la) * scale,
        a.x + gx * (hi-la) * scale, a.y + gy * (hi-la) * scale);
      gradient.addColorStop(0, ink(lo));
      gradient.addColorStop(1, ink(hi));
      ctx.fillStyle = gradient;
    }
    ctx.fill();
    ctx.restore();
  }

  return function draw({width, height, hingeX, top, pageWidth, pageHeight, direction, progress, single}) {
    if (!(width > 0 && height > 0 && pageWidth > 0 && pageHeight > 0)) return;
    const dprX = (vertical ? canvas.height : canvas.width) / width;
    const dprY = (vertical ? canvas.width : canvas.height) / height;
    setPageTransform(1, 0, 0, 1, 0, 0, dprX, dprY);
    ctx.clearRect(0, 0, width, height);
    const t = Math.min(1, Math.max(0, progress));
    if (t < .0001 || t > .9999) {
      const start = t < .5;
      const face = start ? frontImage : backImage;
      const side = start ? direction : -direction;
      const left = side > 0 ? hingeX : hingeX - pageWidth;
      if (face?.naturalWidth && vertical) {
        ctx.save();
        ctx.translate(left, top + pageHeight);
        ctx.rotate(-Math.PI / 2);
        ctx.drawImage(face, 0, 0, pageHeight, pageWidth);
        ctx.restore();
      } else if (face?.naturalWidth) {
        ctx.drawImage(face, left, top, pageWidth, pageHeight);
      } else {
        ctx.fillStyle = paperColor;
        ctx.fillRect(left, top, pageWidth, pageHeight);
      }
      return;
    }

    const rows = width <= 720 ? 10 : 14;
    const cols = Math.max(13, Math.min(24, Math.ceil(pageWidth / 22)));
    const camera = pageWidth * 3.8;
    const centerY = top + pageHeight * .5;
    const midTurn = Math.sin(Math.PI * t);
    // Preserve a visible upper and lower contour even on a tightly fitted phone.
    // Horizontal projection keeps full depth; vertical enlargement uses only
    // the available space around the stationary page.
    const headroom = Math.max(0, Math.min(top, height - top - pageHeight) - 2);
    const verticalDepth = Math.min(1, (2 * headroom / pageHeight) * (camera - pageWidth) / pageWidth);
    const cornerLift = Math.min(pageHeight * .046, pageWidth * .072) * midTurn;
    const mesh = [];
    for (let j = 0; j <= rows; j++) {
      const v = j / rows;
      // The lower corner begins the turn ahead of the top edge, then rejoins it.
      const lead = .20 * (v ** 2.5 - .29) - .035 * Math.sin(Math.PI * v);
      const phase = t + lead * midTurn;
      const bend = Math.min(1.12 * Math.sin(Math.PI * phase), .96 * Math.PI * Math.min(phase, 1 - phase));
      const row = [];
      let x = 0, z = 0;
      for (let i = 0; i <= cols; i++) {
        const s = i / cols;
        if (i) {
          const tangent = Math.PI * phase + (2 * (i - .5) / cols - 1) * bend;
          x += Math.cos(tangent) * pageWidth / cols;
          z += Math.sin(tangent) * pageWidth / cols;
        }
        const angle = Math.PI * phase + (2 * s - 1) * bend;
        const perspective = camera / (camera - z);
        row.push({s, v, x: hingeX + direction * x * perspective,
          y: centerY + (v - .5) * pageHeight * (1 + (perspective - 1) * verticalDepth)
            - cornerLift * s * s * v * v, z,
          shade: Math.max(0, Math.sin(angle)) ** 1.6,
          castX: hingeX + direction * x + z * .11});
      }
      mesh.push(row);
    }

    // A narrow, tilted shadow follows the lifted outer section across the
    // stationary leaves. It falls only within the footprint of the book.
    const nearTip = Math.round(cols * .83);
    const shadowX = mesh[0][nearTip].castX;
    const drift = mesh[rows][nearTip].castX - shadowX;
    const spread = pageWidth * (.035 + .14 * midTurn);
    ctx.save();
    ctx.beginPath();
    ctx.rect(hingeX - (single ? 0 : pageWidth), top, pageWidth * (single ? 1 : 2), pageHeight);
    ctx.clip();
    ctx.transform(1, 0, drift / pageHeight, 1, shadowX, top);
    const shadow = ctx.createLinearGradient(-spread, 0, spread, 0);
    shadow.addColorStop(0, 'rgba(57,38,24,0)');
    shadow.addColorStop(.48, 'rgba(57,38,24,' + (.15 * midTurn) + ')');
    shadow.addColorStop(1, 'rgba(57,38,24,0)');
    ctx.fillStyle = shadow;
    ctx.fillRect(-spread, 0, spread * 2, pageHeight);
    ctx.restore();

    const cells = [];
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < cols; i++) {
        const a = mesh[j][i], b = mesh[j][i+1], c = mesh[j+1][i+1], d = mesh[j+1][i];
        // The single-page reader clips its bound side at this hinge.
        if (single && Math.max(a.x, b.x, c.x, d.x) < hingeX - 1) continue;
        cells.push({a, b, c, d, z: (a.z+b.z+c.z+d.z) * .25});
      }
    }
    cells.sort((l, r) => l.z - r.z);
    for (const {a, b, c, d} of cells) {
      drawTriangle(a, b, c, direction, dprX, dprY, cols);
      drawTriangle(a, c, d, direction, dprX, dprY, cols);
    }
  };
};
