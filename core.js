/* 音乐比对核心算法（纯浏览器端，从 Python 版移植）
 * 输入：16kHz 单声道 Int16 PCM；输出：音符序列与比对结果。
 * 浏览器与 Node 均可使用。
 */
(function (root) {
  "use strict";

  /* ---------------- FFT ---------------- */
  const _tw = {};
  function twiddles(n) {
    if (_tw[n]) return _tw[n];
    const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) {
      const a = -2 * Math.PI * i / n;
      cos[i] = Math.cos(a); sin[i] = Math.sin(a);
    }
    _tw[n] = { cos, sin };
    return _tw[n];
  }

  function fft(re, im, invert) {
    const n = re.length;
    let j = 0;
    for (let i = 0; i < n; i++) {
      if (i < j) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
      let bit = n >> 1;
      while (j & bit) { j ^= bit; bit >>= 1; }
      j ^= bit;
    }
    const { cos, sin } = twiddles(n);
    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1, step = n / len;
      for (let i = 0; i < n; i += len) {
        let k2 = 0;
        for (let k = 0; k < half; k++) {
          const c = cos[k2], s = invert ? -sin[k2] : sin[k2];
          k2 += step;
          const aRe = re[i + k], aIm = im[i + k];
          const bRe = re[i + k + half], bIm = im[i + k + half];
          const vRe = bRe * c - bIm * s;
          const vIm = bRe * s + bIm * c;
          re[i + k] = aRe + vRe; im[i + k] = aIm + vIm;
          re[i + k + half] = aRe - vRe; im[i + k + half] = aIm - vIm;
        }
      }
    }
    if (invert) {
      const inv = 1 / n;
      for (let i = 0; i < n; i++) { re[i] *= inv; im[i] *= inv; }
    }
  }

  function nextPow2(v) { let n = 1; while (n < v) n <<= 1; return n; }

  /* ---------------- 音高轨迹 ---------------- */
  const tick = () => new Promise(r => setTimeout(r, 0));

  async function pitchTrack(x, sr, opt) {
    opt = opt || {};
    const frame = opt.frame || 2048;
    const hop = opt.hop || 512;
    const fmin = opt.fmin || 80, fmax = opt.fmax || 1000;
    if (x.length < frame) return { frames: new Float32Array(0), conf: new Float32Array(0) };

    const nFrames = 1 + Math.floor((x.length - frame) / hop);
    const nfft = nextPow2(2 * frame);
    const win = new Float64Array(frame);
    for (let i = 0; i < frame; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (frame - 1));

    const lagMin = Math.max(2, Math.floor(sr / fmax));
    const lagMax = Math.min(frame - 2, Math.floor(sr / fmin));
    const re = new Float64Array(nfft), im = new Float64Array(nfft);
    const f0 = new Float32Array(nFrames), conf = new Float32Array(nFrames);

    for (let f = 0; f < nFrames; f++) {
      const base = f * hop;
      let sum = 0, sum2 = 0;
      for (let i = 0; i < frame; i++) { const v = x[base + i]; sum += v; sum2 += v * v; }
      const level = Math.sqrt(sum2 / frame);
      if (level < 0.005) continue;
      const mean = sum / frame;
      re.fill(0); im.fill(0);
      for (let i = 0; i < frame; i++) re[i] = (x[base + i] - mean) * win[i];

      fft(re, im, false);
      for (let i = 0; i < nfft; i++) { re[i] = re[i] * re[i] + im[i] * im[i]; im[i] = 0; }
      fft(re, im, true);

      const ac0 = re[0];
      if (!(ac0 > 1e-12)) continue;
      let k = lagMin, best = -Infinity;
      for (let l = lagMin; l < lagMax; l++) { if (re[l] > best) { best = re[l]; k = l; } }
      for (const div of [2, 3]) {
        const cand = Math.round(k / div);
        if (cand >= lagMin && cand < lagMax && re[cand] > 0.85 * re[k]) { k = cand; break; }
      }
      const c = re[k] / ac0;
      if (c < 0.30) continue;
      f0[f] = sr / k; conf[f] = c;

      if ((f & 255) === 255) await tick();
    }
    return { frames: f0, conf };
  }

  /* ---------------- 起音点 ---------------- */
  function findOnsets(x, sr, coarseHop) {
    const win = 256, hop = 128;
    const out = new Set();
    if (x.length < win) return out;
    const cs = new Float64Array(x.length + 1);
    for (let i = 0; i < x.length; i++) cs[i + 1] = cs[i] + x[i] * x[i];
    const idx = [];
    for (let i = 0; i + win <= x.length; i += hop) idx.push(i);
    if (idx.length < 4) return out;
    const e = new Float64Array(idx.length);
    for (let j = 0; j < idx.length; j++) {
      const d = cs[idx[j] + win] - cs[idx[j]];
      e[j] = Math.sqrt(Math.max(d, 0) / win);
    }
    const sorted = Array.from(e).sort((a, b) => a - b);
    const floor = 0.30 * sorted[sorted.length >> 1];
    let last = -999;
    for (let i = 2; i < e.length; i++) {
      let lo = Infinity;
      for (let j = Math.max(0, i - 5); j < i; j++) if (e[j] < lo) lo = e[j];
      if (e[i] > 2.2 * Math.max(lo, 1e-9) && e[i] > floor && e[i] > 0.01) {
        const t = idx[i] / sr;
        const fr = Math.floor(t * sr / coarseHop);
        if (fr - last > 2) { out.add(fr); last = fr; }
      }
    }
    return out;
  }

  /* ---------------- 音符切分 ---------------- */
  function trackToNotes(track, sr, hop, onsets) {
    const f0 = track.frames, n = f0.length;
    const voiced = new Uint8Array(n);
    const idx = [];
    for (let i = 0; i < n; i++) if (f0[i] > 0) { voiced[i] = 1; idx.push(i); }
    if (idx.length < 3) return [];

    // 平滑（在发声帧上做 5 点中值）
    const vals = idx.map(i => f0[i]);
    for (let j = 0; j < vals.length; j++) {
      const lo = Math.max(0, j - 2), hi = Math.min(vals.length, j + 3);
      const part = vals.slice(lo, hi).sort((a, b) => a - b);
      f0[idx[j]] = part[part.length >> 1];
    }

    const onsetsSet = onsets || new Set();
    const minFrames = 3;
    const notes = [];
    let cur = -1, start = 0;
    for (let i = 0; i < n; i++) {
      const m = voiced[i] ? Math.round(69 + 12 * Math.log2(f0[i] / 440)) : 0;
      const newNote = m !== cur;
      const reAttack = (m === cur && cur > 0 && onsetsSet.has(i) && (i - start) >= 3);
      if (newNote || reAttack) {
        if (cur > 0 && (i - start) >= minFrames) notes.push([cur, (i - start) * hop / sr]);
        cur = m; start = i;
      }
    }
    if (cur > 0 && (n - start) >= minFrames) notes.push([cur, (n - start) * hop / sr]);
    return notes;
  }

  async function pcmToNotes(pcm, sr, hop) {
    hop = hop || 512;
    const x = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) x[i] = pcm[i] / 32768;
    const dur = pcm.length / sr;
    if (dur < 1) return { notes: [], dur };
    const track = await pitchTrack(x, sr, { frame: 2048, hop });
    const onsets = findOnsets(x, sr, hop);
    return { notes: trackToNotes(track, sr, hop, onsets), dur };
  }

  /* ---------------- 相似度 ---------------- */
  function intervalsOf(notes) {
    const out = [];
    for (let i = 1; i < notes.length; i++) out.push(notes[i][0] - notes[i - 1][0]);
    return out;
  }
  function contourOf(ivs) {
    return ivs.map(d => {
      if (d === 0) return "0";
      const a = Math.abs(d);
      const b = a <= 2 ? 1 : (a <= 5 ? 2 : 3);
      return (d > 0 ? "u" : "d") + b;
    });
  }
  function rhythmOf(durs) {
    if (!durs.length) return [];
    const s = durs.slice().sort((a, b) => a - b);
    const med = s[s.length >> 1];
    if (!(med > 0)) return [];
    const grid = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4];
    return durs.map(v => {
      const r = v / med;
      let near = grid[0];
      for (const g of grid) if (Math.abs(g - r) < Math.abs(near - r)) near = g;
      if (Math.abs(near - r) > 0.6 * near) near = Math.max(0.25, Math.round(r * 4) / 4);
      return near.toFixed(2);
    });
  }

  function lcsBlocks(a, b) {
    const n = a.length, m = b.length;
    const w = m + 1;
    const dp = new Int32Array((n + 1) * w);
    for (let i = n - 1; i >= 0; i--) {
      for (let j = m - 1; j >= 0; j--) {
        dp[i * w + j] = (a[i] === b[j])
          ? dp[(i + 1) * w + j + 1] + 1
          : Math.max(dp[(i + 1) * w + j], dp[i * w + j + 1]);
      }
    }
    const blocks = [];
    let i = 0, j = 0, cur = null;
    while (i < n && j < m) {
      if (a[i] === b[j]) {
        if (!cur || cur.a + cur.size !== i || cur.b + cur.size !== j) {
          cur = { a: i, b: j, size: 0 };
          blocks.push(cur);
        }
        cur.size++; i++; j++;
      } else if (dp[(i + 1) * w + j] >= dp[i * w + j + 1]) {
        i++;
      } else {
        j++;
      }
    }
    return blocks;
  }

  function verdict(score) {
    if (score >= 0.75) return ["高度相似", "旋律骨架大面积重合，建议停止使用并核实授权，必要时请专业人士出具意见。", "high"];
    if (score >= 0.55) return ["中度相似", "存在成片的旋律重合，使用前建议取得授权或做实质性改写。", "mid"];
    if (score >= 0.35) return ["低度相似", "有局部片段接近，属于需要人工复核的灰色地带。", "low"];
    return ["未见显著相似", "未发现足以构成实质性相似的旋律重合，可以继续观察。", "none"];
  }

  function analyze(notesA, notesB) {
    const ivA = intervalsOf(notesA), ivB = intervalsOf(notesB);
    if (ivA.length < 2 || ivB.length < 2) return null;
    const ctA = contourOf(ivA), ctB = contourOf(ivB);
    const rhA = rhythmOf(notesA.slice(1).map(n => n[1]));
    const rhB = rhythmOf(notesB.slice(1).map(n => n[1]));

    let blocks = lcsBlocks(ivA, ivB).filter(b => b.size >= 2);
    let matched = 0, conHit = 0, rhyHit = 0;
    for (const b of blocks) {
      matched += b.size;
      for (let k = 0; k < b.size; k++) {
        if (ctA[b.a + k] === ctB[b.b + k]) conHit++;
        if (rhA[b.a + k] === rhB[b.b + k]) rhyHit++;
      }
    }
    const coverage = 2 * matched / (ivA.length + ivB.length);
    const conM = matched ? conHit / matched : 0;
    const rhyM = matched ? rhyHit / matched : 0;
    const factor = 0.72 + 0.18 * conM + 0.10 * rhyM;
    let score = coverage * factor;

    let longest = null;
    for (const b of blocks) if (!longest || b.size > longest.size) longest = b;
    const longestSize = longest ? longest.size : 0;
    const fragment = Math.min(1, Math.max(0, (longestSize - 3) / 9));
    score = Math.max(score, fragment);

    const [level, advice, tag] = verdict(score);
    return {
      score, level, advice, tag,
      coverage, contour: conM, rhythm: rhyM,
      longest: longestSize,
      spanA: longest ? [longest.a, longest.a + longest.size] : [0, 0],
      spanB: longest ? [longest.b, longest.b + longest.size] : [0, 0],
      nA: notesA.length, nB: notesB.length,
      blocks
    };
  }

  function noteTimes(notes) {
    let t = 0; const out = [];
    for (const [m, d] of notes) { out.push([m, t, d]); t += d; }
    return out;
  }

  function buildSegments(notesA, notesB, blocks, limit) {
    const ta = noteTimes(notesA), tb = noteTimes(notesB);
    const arr = blocks.filter(b => b.size >= 2).slice().sort((x, y) => y.size - x.size);
    const segs = [];
    for (const b of arr.slice(0, limit || 6)) {
      const ai = Math.min(b.a, ta.length - 1), bi = Math.min(b.b, tb.length - 1);
      const aj = Math.min(b.a + b.size, ta.length - 1), bj = Math.min(b.b + b.size, tb.length - 1);
      segs.push({
        a0: ta[ai][1], a1: ta[aj][1] + ta[aj][2],
        b0: tb[bi][1], b1: tb[bj][1] + tb[bj][2],
        iv: b.size, notes: b.size + 1
      });
    }
    return segs;
  }

  function quality(notes, dur) {
    if (dur <= 0) return { ok: false, rate: 0 };
    const rate = notes.length / dur;
    return { ok: rate >= 0.25 && rate <= 4.0 && notes.length >= 8, rate: Math.round(rate * 100) / 100 };
  }

  function fmtTime(sec) {
    const m = Math.floor(sec / 60), s = sec - m * 60;
    return String(m).padStart(2, "0") + ":" + s.toFixed(2).padStart(5, "0");
  }

  function textReport(nameA, nameB, rep, segs, durA, durB, qa, qb) {
    const L = [];
    L.push("音乐作品实质性相似  技术比对报告（参考）");
    L.push("=".repeat(46));
    L.push("生成时间：" + new Date().toLocaleString("zh-CN"));
    L.push("");
    L.push("一、比对对象");
    L.push("  作品 A（原曲）：" + nameA);
    L.push("    时长 " + durA.toFixed(1) + " 秒，提取旋律音符 " + rep.nA + " 个");
    L.push("  作品 B（待测）：" + nameB);
    L.push("    时长 " + durB.toFixed(1) + " 秒，提取旋律音符 " + rep.nB + " 个");
    L.push("");
    L.push("二、比对方法");
    L.push("  1. 将音频降为单声道 44.1 kHz，用自相关法逐帧估计基频，得到音高轨迹；");
    L.push("  2. 依短时能量检测起音点，切分为音符并量化到十二平均律；");
    L.push("  3. 把音符序列转为音程序列（相邻音的半音差），因此转调不影响比对；");
    L.push("  4. 以最长公共子序列找出成片重合的音程片段，重合率为主分，");
    L.push("     音高走向与节奏型仅在重合区内加权；连续重合过长时单独提级。");
    L.push("");
    L.push("三、比对结果");
    L.push("  相似度指数：" + (rep.score * 100).toFixed(1) + " / 100   判定档位：" + rep.level);
    L.push("  旋律重合率 " + (rep.coverage * 100).toFixed(1) + "%，重合区走向一致 " +
      (rep.contour * 100).toFixed(1) + "%，重合区节奏一致 " + (rep.rhythm * 100).toFixed(1) + "%");
    L.push("  最长连续相同音程 " + rep.longest + " 个（约 " + (rep.longest + 1) + " 个音）");
    L.push("");
    L.push("四、重合片段（按长度排序）");
    if (segs.length) {
      segs.forEach((s, i) => {
        L.push("  " + (i + 1) + ". A " + fmtTime(s.a0) + "–" + fmtTime(s.a1) +
          "  ↔  B " + fmtTime(s.b0) + "–" + fmtTime(s.b1) + "   连续 " + s.iv + " 个音程");
      });
    } else {
      L.push("  未发现长度 ≥ 2 个音程的成片重合。");
    }
    L.push("");
    L.push("五、技术意见");
    L.push("  " + rep.advice);
    if (!(qa.ok && qb.ok)) {
      L.push("  注意：至少一方旋律提取质量偏低（可能是多声部、鼓点密集或录音嘈杂），");
      L.push("  本次结果的可信度有限，建议改用单声部哼唱或清唱片段复核。");
    }
    L.push("");
    L.push("六、局限性");
    L.push("  本比对只针对「旋律骨架」，不涉及编曲、配器、和弦、音色、采样与律动；");
    L.push("  歌词、标题、封面亦不在比对范围。多声部音频的音高提取可能失效。");
    L.push("");
    L.push("七、声明");
    L.push("  本报告由程序自动生成，属于技术性初筛，不构成法律意见，也不能替代");
    L.push("  司法鉴定。是否构成侵权，须结合接触可能性、独创性高度、实质性相似");
    L.push("  的整体判断，由专业人士作出。");
    return L.join("\n");
  }

  const api = {
    pitchTrack, findOnsets, trackToNotes, pcmToNotes,
    analyze, buildSegments, quality, textReport, fmtTime, verdict, intervalsOf
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.MusicCore = api;
})(typeof window !== "undefined" ? window : globalThis);
