#!/usr/bin/env python3
"""
Watermark Remover - GUI Application
Detecta y elimina marcas de agua estáticas de videos usando inpainting.

Requisitos: pip install opencv-python Pillow numpy
Opcional:   ffmpeg instalado en el sistema (para preservar audio)
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
import threading
import os
import subprocess
import tempfile
import shutil
from PIL import Image, ImageTk


# ─────────────────────────────────────────────
#  Paleta de colores (Catppuccin Mocha)
# ─────────────────────────────────────────────
C = {
    "base":    "#1e1e2e",
    "mantle":  "#181825",
    "surface": "#313244",
    "overlay": "#45475a",
    "text":    "#cdd6f4",
    "subtext": "#6c7086",
    "blue":    "#89b4fa",
    "green":   "#a6e3a1",
    "red":     "#f38ba8",
    "yellow":  "#f9e2af",
    "mauve":   "#cba6f7",
    "peach":   "#fab387",
}


class WatermarkRemoverApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Watermark Video Eraser")
        self.geometry("980x680")
        self.minsize(800, 580)
        self.configure(bg=C["base"])

        # ── Estado ──
        self.video_path: str | None = None
        self.output_path: str | None = None
        self.mask: np.ndarray | None = None
        self.mask_region: tuple | None = None   # (x, y, w, h)
        self.cap: cv2.VideoCapture | None = None
        self.current_frame_bgr: np.ndarray | None = None
        self.total_frames: int = 0
        self.is_processing: bool = False
        self.preview_info = {"scale": 1.0, "xo": 0, "yo": 0, "fw": 1, "fh": 1}
        self.drawing_start: tuple | None = None
        self.drag_mode: str | None = None  # None, "draw", "move", "resize_tl", etc.
        self.drag_offset: tuple = (0, 0)

        self._setup_styles()
        self._build_ui()

    # ─────────────────────────────────────────
    #  Estilos ttk
    # ─────────────────────────────────────────
    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure("TFrame",      background=C["base"])
        style.configure("Panel.TFrame", background=C["mantle"])

        style.configure("TLabel",
                        background=C["base"], foreground=C["text"],
                        font=("Segoe UI", 10))
        style.configure("Panel.TLabel",
                        background=C["mantle"], foreground=C["text"],
                        font=("Segoe UI", 10))
        style.configure("Title.TLabel",
                        background=C["base"], foreground=C["blue"],
                        font=("Segoe UI", 14, "bold"))
        style.configure("Section.TLabel",
                        background=C["mantle"], foreground=C["green"],
                        font=("Segoe UI", 10, "bold"))
        style.configure("Muted.TLabel",
                        background=C["mantle"], foreground=C["subtext"],
                        font=("Segoe UI", 9))
        style.configure("Good.TLabel",
                        background=C["mantle"], foreground=C["green"],
                        font=("Segoe UI", 9))
        style.configure("Bad.TLabel",
                        background=C["mantle"], foreground=C["red"],
                        font=("Segoe UI", 9))

        style.configure("TButton",
                        background=C["surface"], foreground=C["text"],
                        font=("Segoe UI", 10), borderwidth=0,
                        focuscolor=C["blue"], padding=(10, 6))
        style.map("TButton",
                  background=[("active", C["blue"]), ("disabled", C["overlay"])],
                  foreground=[("active", C["base"]), ("disabled", C["subtext"])])

        style.configure("Accent.TButton",
                        background=C["blue"], foreground=C["base"],
                        font=("Segoe UI", 10, "bold"), padding=(10, 8))
        style.map("Accent.TButton",
                  background=[("active", C["mauve"]), ("disabled", C["overlay"])],
                  foreground=[("disabled", C["subtext"])])

        style.configure("TProgressbar",
                        background=C["blue"], troughcolor=C["surface"],
                        borderwidth=0, thickness=6)

        style.configure("TScale",
                        background=C["mantle"], troughcolor=C["surface"],
                        sliderthickness=14)

        style.configure("TSpinbox",
                        fieldbackground=C["surface"], foreground=C["text"],
                        borderwidth=0, arrowsize=12)

        style.configure("TCombobox",
                        fieldbackground=C["surface"], foreground=C["text"],
                        background=C["surface"], borderwidth=0)
        style.map("TCombobox",
                  fieldbackground=[("readonly", C["surface"])],
                  foreground=[("readonly", C["text"])])

        style.configure("TSeparator", background=C["overlay"])

    # ─────────────────────────────────────────
    #  UI principal
    # ─────────────────────────────────────────
    def _build_ui(self):
        outer = ttk.Frame(self)
        outer.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)

        # ── Panel izquierdo ──
        left = tk.Frame(outer, bg=C["mantle"], width=270,
                        highlightthickness=1, highlightbackground=C["overlay"])
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))
        left.pack_propagate(False)

        inner = ttk.Frame(left, style="Panel.TFrame")
        inner.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)

        ttk.Label(inner, text="Watermark Video Eraser",
                  style="Title.TLabel",
                  background=C["mantle"]).pack(anchor=tk.W, pady=(0, 18))

        # ── Paso 1 ──
        self._section_label(inner, "① Cargar Video")
        self.video_lbl = ttk.Label(inner, text="Ningún video seleccionado",
                                    style="Muted.TLabel", wraplength=230)
        self.video_lbl.pack(anchor=tk.W, pady=(0, 6))
        ttk.Button(inner, text="📂  Seleccionar Video",
                   command=self.load_video).pack(fill=tk.X, pady=(0, 16))

        # ── Paso 2 ──
        self._section_label(inner, "② Selección Manual")

        ttk.Label(inner, text="Dibuja un rectángulo sobre la marca de agua en la vista previa.",
                  style="Muted.TLabel", wraplength=230, justify=tk.LEFT).pack(anchor=tk.W, pady=(0, 10))

        row3 = ttk.Frame(inner, style="Panel.TFrame")
        row3.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(row3, text="Radio de inpainting:", style="Panel.TLabel").pack(side=tk.LEFT)
        self.radius_var = tk.IntVar(value=5)
        ttk.Spinbox(row3, from_=1, to=25, textvariable=self.radius_var,
                    width=4).pack(side=tk.RIGHT)

        row_blur = ttk.Frame(inner, style="Panel.TFrame")
        row_blur.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(row_blur, text="Suavizado (Blur):", style="Panel.TLabel").pack(side=tk.LEFT)
        self.blur_var = tk.IntVar(value=4)
        ttk.Spinbox(row_blur, from_=0, to=20, textvariable=self.blur_var,
                    width=4).pack(side=tk.RIGHT)

        self.clear_btn = ttk.Button(inner, text="🗑️  Limpiar Selección",
                                     command=self.clear_selection, state=tk.DISABLED)
        self.clear_btn.pack(fill=tk.X, pady=(0, 6))

        self.region_lbl = ttk.Label(inner, text="Región: no seleccionada",
                                     style="Muted.TLabel")
        self.region_lbl.pack(anchor=tk.W, pady=(0, 16))

        # ── Paso 3 ──
        self._section_label(inner, "③ Procesar Video")

        row4 = ttk.Frame(inner, style="Panel.TFrame")
        row4.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(row4, text="Método:", style="Panel.TLabel").pack(side=tk.LEFT)
        self.method_var = tk.StringVar(value="TELEA")
        cb = ttk.Combobox(row4, textvariable=self.method_var,
                           values=["TELEA", "Navier-Stokes"], width=14, state="readonly")
        cb.pack(side=tk.RIGHT)

        self.process_btn = ttk.Button(inner, text="▶  Procesar Video",
                                       style="Accent.TButton",
                                       command=self.process_video, state=tk.DISABLED)
        self.process_btn.pack(fill=tk.X, pady=(0, 10))

        self.progress_var = tk.DoubleVar()
        ttk.Progressbar(inner, variable=self.progress_var,
                         maximum=100).pack(fill=tk.X, pady=(0, 6))

        self.status_lbl = ttk.Label(inner, text="Esperando...",
                                     style="Muted.TLabel")
        self.status_lbl.pack(anchor=tk.W)

        # ── Panel derecho (preview) ──
        right = ttk.Frame(outer)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        top_row = ttk.Frame(right)
        top_row.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(top_row, text="Vista Previa",
                  font=("Segoe UI", 11, "bold"),
                  foreground=C["text"]).pack(side=tk.LEFT)
        self.frame_lbl = ttk.Label(top_row, text="",
                                    foreground=C["subtext"])
        self.frame_lbl.pack(side=tk.LEFT, padx=12)
        self.slider = ttk.Scale(top_row, from_=0, to=100, orient=tk.HORIZONTAL,
                                 command=self._on_slider)
        self.slider.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        self.canvas = tk.Canvas(right, bg=C["mantle"], cursor="crosshair",
                                 highlightthickness=1,
                                 highlightbackground=C["overlay"])
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<Button-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

    def _section_label(self, parent, text):
        ttk.Label(parent, text=text, style="Section.TLabel").pack(anchor=tk.W)
        ttk.Separator(parent, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(4, 8))

    # ─────────────────────────────────────────
    #  Cargar video
    # ─────────────────────────────────────────
    def load_video(self):
        path = filedialog.askopenfilename(
            title="Seleccionar video",
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.webm *.flv"),
                       ("Todos", "*.*")]
        )
        if not path:
            return

        self.video_path = path
        self.mask = None
        self.mask_region = None

        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(path)

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.slider.config(to=max(self.total_frames - 1, 1))
        self.slider.set(0)

        name = os.path.basename(path)
        dur = self.total_frames / fps if fps > 0 else 0
        self.video_lbl.config(
            text=f"{name}\n{w}×{h}  •  {fps:.1f} fps  •  {dur:.1f}s",
            foreground=C["text"]
        )
        self.region_lbl.config(text="Región: no seleccionada", style="Muted.TLabel")
        self.process_btn.config(state=tk.DISABLED)
        self.clear_btn.config(state=tk.DISABLED)
        self._set_status(f"Listo — {self.total_frames} frames")
        self._show_frame(0)

    # ─────────────────────────────────────────
    #  Preview
    # ─────────────────────────────────────────
    def _show_frame(self, idx: int):
        if not self.cap:
            return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = self.cap.read()
        if not ret:
            return
        self.current_frame_bgr = frame.copy()
        self.frame_lbl.config(text=f"Frame {idx}/{self.total_frames}")
        self._render_preview(frame)

    def _render_preview(self, frame: np.ndarray):
        draw = frame.copy()
        
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return

        fh, fw = draw.shape[:2]
        scale = min(cw / fw, ch / fh)
        nw, nh = int(fw * scale), int(fh * scale)
        xo = (cw - nw) // 2
        yo = (ch - nh) // 2
        
        self.preview_info = {
            "scale": scale, "xo": xo, "yo": yo, "fw": fw, "fh": fh
        }

        if self.mask_region:
            x, y, w, h = self.mask_region
            # Color: Catppuccin Blue (89, 180, 250)
            color = (250, 180, 137) # BGR
            
            # Semi-transparent overlay
            overlay = draw.copy()
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
            cv2.addWeighted(overlay, 0.2, draw, 0.8, 0, draw)
            
            # Border
            cv2.rectangle(draw, (x, y), (x + w, y + h), color, 2)
            
            # Label
            label = f"{w}x{h}px"
            cv2.putText(draw, label, (x, max(y - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            
            # Handles (corners)
            r = int(5 / scale) # radius in image space
            for px, py in [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]:
                cv2.rectangle(draw, (px - r, py - r), (px + r, py + r), color, -1)

        rgb = cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(img)

        self.canvas.delete("all")
        self.canvas.create_image(xo, yo, anchor=tk.NW, image=self._photo)

    def _on_slider(self, val):
        self._show_frame(int(float(val)))

    def _on_canvas_resize(self, _event):
        if self.current_frame_bgr is not None:
            self._render_preview(self.current_frame_bgr)

    # ─────────────────────────────────────────
    #  Manual Selection
    # ─────────────────────────────────────────
    def _on_mouse_down(self, event):
        if self.current_frame_bgr is None:
            return
        
        p = self.preview_info
        ix = (event.x - p["xo"]) / p["scale"]
        iy = (event.y - p["yo"]) / p["scale"]
        
        # Threshold for handles
        ht = 10 / p["scale"]
        
        if self.mask_region:
            x, y, w, h = self.mask_region
            
            # Corner Resize Check
            if abs(ix - x) < ht and abs(iy - y) < ht:
                self.drag_mode = "res_tl"
            elif abs(ix - (x + w)) < ht and abs(iy - y) < ht:
                self.drag_mode = "res_tr"
            elif abs(ix - x) < ht and abs(iy - (y + h)) < ht:
                self.drag_mode = "res_bl"
            elif abs(ix - (x + w)) < ht and abs(iy - (y + h)) < ht:
                self.drag_mode = "res_br"
            # Move Check
            elif x < ix < x + w and y < iy < y + h:
                self.drag_mode = "move"
                self.drag_offset = (ix - x, iy - y)
            else:
                self.drag_mode = "draw"
                self.drawing_start = (ix, iy)
                self.mask_region = None
        else:
            self.drag_mode = "draw"
            self.drawing_start = (ix, iy)

    def _on_mouse_drag(self, event):
        if self.drag_mode is None or self.current_frame_bgr is None:
            return
        
        p = self.preview_info
        ix = (event.x - p["xo"]) / p["scale"]
        iy = (event.y - p["yo"]) / p["scale"]
        
        # Clamp
        ix = max(0, min(ix, p["fw"]))
        iy = max(0, min(iy, p["fh"]))
        
        if self.drag_mode == "draw":
            x1, y1 = self.drawing_start
            x, y = int(min(x1, ix)), int(min(y1, iy))
            w, h = int(abs(x1 - ix)), int(abs(y1 - iy))
            if w > 1 and h > 1:
                self.mask_region = (x, y, w, h)
                
        elif self.drag_mode == "move":
            ox, oy = self.drag_offset
            x, y, w, h = self.mask_region
            nx, ny = int(ix - ox), int(iy - oy)
            # Bound check for move
            nx = max(0, min(nx, p["fw"] - w))
            ny = max(0, min(ny, p["fh"] - h))
            self.mask_region = (nx, ny, w, h)
            
        elif self.drag_mode.startswith("res_"):
            x, y, w, h = self.mask_region
            x2, y2 = x + w, y + h
            
            if self.drag_mode == "res_tl":
                x, y = int(ix), int(iy)
            elif self.drag_mode == "res_tr":
                x2, y = int(ix), int(iy)
            elif self.drag_mode == "res_bl":
                x, y2 = int(ix), int(iy)
            elif self.drag_mode == "res_br":
                x2, y2 = int(ix), int(iy)
            
            # Ensure x < x2 and y < y2
            nx, ny = min(x, x2), min(y, y2)
            nw, nh = abs(x2 - x), abs(y2 - y)
            if nw > 1 and nh > 1:
                self.mask_region = (nx, ny, nw, nh)

        self._render_preview(self.current_frame_bgr)

    def _on_mouse_up(self, event):
        if self.mask_region:
            x, y, w, h = self.mask_region
            p = self.preview_info
            # Update mask
            self.mask = np.zeros((p["fh"], p["fw"]), dtype=np.uint8)
            self.mask[y:y+h, x:x+w] = 255
            
            self.region_lbl.config(
                text=f"✓  ({x}, {y}) — {w}x{h} px",
                style="Good.TLabel"
            )
            self.process_btn.config(state=tk.NORMAL)
            self.clear_btn.config(state=tk.NORMAL)
            self._set_status("Región lista para procesar")
        
        self.drag_mode = None
        self.drawing_start = None

    def clear_selection(self):
        self.mask = None
        self.mask_region = None
        self.region_lbl.config(text="Región: no seleccionada", style="Muted.TLabel")
        self.process_btn.config(state=tk.DISABLED)
        self.clear_btn.config(state=tk.DISABLED)
        if self.current_frame_bgr is not None:
            self._render_preview(self.current_frame_bgr)

    # ─────────────────────────────────────────
    #  Procesamiento
    # ─────────────────────────────────────────
    def process_video(self):
        if not self.video_path or self.mask is None:
            return

        out_path = filedialog.asksaveasfilename(
            title="Guardar video procesado",
            defaultextension=".mp4",
            initialfile="output_sin_marca",
            filetypes=[("MP4", "*.mp4"), ("AVI", "*.avi")]
        )
        if not out_path:
            return

        self.output_path = out_path
        self.is_processing = True
        self.process_btn.config(state=tk.DISABLED)
        self.clear_btn.config(state=tk.DISABLED)
        threading.Thread(target=self._process_thread, daemon=True).start()

    def _process_thread(self):
        try:
            cap = cv2.VideoCapture(self.video_path)
            fps     = cap.get(cv2.CAP_PROP_FPS) or 30
            width   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            method = (cv2.INPAINT_TELEA
                      if self.method_var.get() == "TELEA"
                      else cv2.INPAINT_NS)
            radius = self.radius_var.get()
            blur_size = self.blur_var.get()

            # Preparar máscara con blur si es necesario
            process_mask = self.mask.copy()
            if blur_size > 0:
                # El kernel debe ser impar
                k = blur_size * 2 + 1
                process_mask = cv2.GaussianBlur(process_mask, (k, k), 0)
                # Re-umbralizar un poco para que no se pierda la zona central
                _, process_mask = cv2.threshold(process_mask, 10, 255, cv2.THRESH_BINARY)

            tmp_dir   = tempfile.mkdtemp()
            tmp_video = os.path.join(tmp_dir, "no_audio.mp4")

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(tmp_video, fourcc, fps, (width, height))

            idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                result = cv2.inpaint(frame, process_mask, radius, method)
                out.write(result)
                idx += 1
                pct = idx / total * 90
                self.after(0, self.progress_var.set, pct)
                self.after(0, self._set_status,
                           f"Procesando frame {idx}/{total}…")

            cap.release()
            out.release()

            self.after(0, self._set_status, "Combinando audio…")
            self._merge_audio(tmp_video, self.video_path, self.output_path)
            shutil.rmtree(tmp_dir, ignore_errors=True)

            self.after(0, self._process_done)

        except Exception as e:
            self.after(0, messagebox.showerror, "Error", str(e))
            self.after(0, self._process_reset)

    def _merge_audio(self, video_mute: str, source: str, dest: str):
        """Copia el audio del video original al video procesado via ffmpeg."""
        try:
            cmd = [
                "ffmpeg", "-y",
                "-i", video_mute,
                "-i", source,
                "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                "-c:a", "aac", "-b:a", "192k",
                "-map", "0:v:0",
                "-map", "1:a:0?",
                "-shortest",
                dest,
            ]
            result = subprocess.run(cmd, capture_output=True, timeout=600)
            if result.returncode != 0:
                # Si falla libx264, usar copy
                cmd2 = [
                    "ffmpeg", "-y",
                    "-i", video_mute,
                    "-i", source,
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-map", "0:v:0",
                    "-map", "1:a:0?",
                    "-shortest",
                    dest,
                ]
                subprocess.run(cmd2, capture_output=True, timeout=600)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            # ffmpeg no disponible → copiar video sin audio
            shutil.copy(video_mute, dest)

    def _process_done(self):
        self.progress_var.set(100)
        self._set_status("✓ Video procesado y guardado")
        self.process_btn.config(state=tk.NORMAL)
        self.clear_btn.config(state=tk.NORMAL)
        self.is_processing = False
        messagebox.showinfo("¡Listo!",
                            f"Video guardado en:\n{self.output_path}")

    def _process_reset(self):
        self.process_btn.config(state=tk.NORMAL)
        self.clear_btn.config(state=tk.NORMAL)
        self.is_processing = False
        self.progress_var.set(0)

    # ─────────────────────────────────────────
    #  Helpers
    # ─────────────────────────────────────────
    def _set_status(self, msg: str):
        self.status_lbl.config(text=msg)

    def on_close(self):
        if self.cap:
            self.cap.release()
        self.destroy()


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app = WatermarkRemoverApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
