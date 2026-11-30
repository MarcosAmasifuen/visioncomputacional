import os
import sys
import time
from collections import deque
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import torch
import numpy as np
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Asegurar acceso a los módulos del proyecto (funcione en scripts/ o en la raíz)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
for ruta in (CURRENT_DIR, PARENT_DIR):
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

BASE_DIR = PARENT_DIR if os.path.exists(os.path.join(PARENT_DIR, "models")) else CURRENT_DIR

from models.spatiotemporal_vit import SpatioTemporalViT
from data.transforms import get_val_transforms


class AppMonitoreoViT3D:
    def __init__(self, root):
        self.root = root
        self.root.title("Análisis Cinematográfico ViT-3D & XAI")
        self.root.geometry("1160x760")
        self.root.configure(bg="#f0f0f0")
        self.root.protocol("WM_DELETE_WINDOW", self.cerrar_aplicacion)

        # 1. Configuración del modelo ViT-3D
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seq_length = 5
        self.img_size = 224
        self.classes = ["NORMAL", "VIOLENCIA DETECTADA", "ARMA DETECTADA"]

        self.frame_buffer = deque(maxlen=self.seq_length)
        self.ema_probs = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.alpha_attack = 0.65
        self.alpha_decay = 0.15

        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=120, varThreshold=36, detectShadows=False
        )
        self.ultimas_caracteristicas_espaciales = None

        # Control de reproducción de video SCVD
        self.cap = None
        self.en_reproduccion = False
        self.pausado = False
        self.mostrar_xai = False

        # Serie temporal para gráfica inferior
        self.tiempo_inicio = time.time()
        self.tiempos_hist = deque(maxlen=150)
        self.riesgo_hist = deque(maxlen=150)
        self.fps_estimado = 0.0
        self.ultimo_tiempo_frame = time.time()

        self.transform = get_val_transforms(img_size=self.img_size)
        self.model = self._cargar_modelo_vit3d()

        self._construir_interfaz()

    def _cargar_modelo_vit3d(self):
        ruta_modelo = os.path.join(BASE_DIR, "models", "spatiotemporal_vit_epoch_8.pth")
        model = SpatioTemporalViT(num_classes=3, num_frames=self.seq_length).to(self.device)

        if os.path.exists(ruta_modelo):
            state_dict = torch.load(ruta_modelo, map_location=self.device, weights_only=True)
            model.load_state_dict(state_dict)
            print(f"[*] Modelo ViT-3D cargado en {self.device}")
        else:
            messagebox.showwarning(
                "Pesos no encontrados",
                f"No se encontró el archivo:\n{ruta_modelo}"
            )

        model.eval()
        self._registrar_hook_xai(model)
        return model

    def _registrar_hook_xai(self, model):
        def hook_fn(module, inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            if tensor.ndim == 3 and tensor.shape[1] == 197:
                self.ultimas_caracteristicas_espaciales = tensor[:, 1:, :].detach()

        for name, module in model.named_modules():
            if name.endswith("encoder.ln") or name.endswith("vit.layernorm") or name.endswith("norm"):
                module.register_forward_hook(hook_fn)
                break

    def _construir_interfaz(self):
        frame_superior = tk.Frame(self.root, bg="#f0f0f0")
        frame_superior.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(10, 5))

        # Visor izquierdo
        frame_video = tk.Frame(frame_superior, bg="#1e1e1e", bd=1, relief=tk.SUNKEN)
        frame_video.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        self.lbl_video = tk.Label(
            frame_video,
            text="CARGUE UN VIDEO DEL DATASET SCVD PARA INICIAR EL ANÁLISIS",
            fg="#cccccc",
            bg="#1e1e1e",
            font=("Segoe UI", 11, "bold")
        )
        self.lbl_video.pack(fill=tk.BOTH, expand=True)

        # Panel derecho
        panel_derecho = tk.Frame(frame_superior, bg="#ffffff", width=300, bd=1, relief=tk.GROOVE)
        panel_derecho.pack(side=tk.RIGHT, fill=tk.Y)
        panel_derecho.pack_propagate(False)

        # CONTROL DE MANDO
        tk.Label(
            panel_derecho, text="CONTROL DE MANDO", bg="#ffffff", fg="#222222",
            font=("Segoe UI", 11, "bold")
        ).pack(pady=(14, 8))

        style = ttk.Style()
        style.configure("TButton", font=("Segoe UI", 9), padding=5)

        ttk.Button(
            panel_derecho,
            text="Cargar Video (Dataset SCVD)",
            command=self.cargar_video_archivo
        ).pack(fill=tk.X, padx=22, pady=4)

        ttk.Button(
            panel_derecho,
            text="Pausar / Reanudar",
            command=self.alternar_pausa
        ).pack(fill=tk.X, padx=22, pady=4)

        self.btn_xai = ttk.Button(
            panel_derecho,
            text="Ver Análisis XAI (Heatmap)",
            command=self.alternar_xai
        )
        self.btn_xai.pack(fill=tk.X, padx=22, pady=4)

        ttk.Separator(panel_derecho, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=15, pady=14)

        # TELEMETRÍA EN VIVO
        tk.Label(
            panel_derecho, text="TELEMETRÍA EN VIVO", bg="#ffffff", fg="#222222",
            font=("Segoe UI", 11, "bold")
        ).pack(pady=(2, 6))

        self.lbl_estado = tk.Label(
            panel_derecho, text="ESTADO: EN ESPERA", bg="#ffffff", fg="#16a34a",
            font=("Segoe UI", 10, "bold")
        )
        self.lbl_estado.pack(pady=3)

        self.lbl_certeza = tk.Label(
            panel_derecho, text="Certeza (Softmax): 0.0%", bg="#ffffff", fg="#333333",
            font=("Consolas", 10)
        )
        self.lbl_certeza.pack(pady=2)

        self.lbl_fps = tk.Label(
            panel_derecho, text="Procesamiento: 0 FPS", bg="#ffffff", fg="#333333",
            font=("Consolas", 10)
        )
        self.lbl_fps.pack(pady=2)

        ttk.Separator(panel_derecho, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=15, pady=14)

        # MÉTRICAS DE ARTEFACTO
        tk.Label(
            panel_derecho, text="MÉTRICAS DE ARTEFACTO", bg="#ffffff", fg="#222222",
            font=("Segoe UI", 11, "bold")
        ).pack(pady=(2, 6))

        tabla_frame = tk.Frame(panel_derecho, bg="#ffffff")
        tabla_frame.pack(fill=tk.X, padx=12, pady=4)

        self.tree = ttk.Treeview(
            tabla_frame, columns=("Variable", "Valor"), show="headings", height=5
        )
        self.tree.heading("Variable", text="Variable")
        self.tree.heading("Valor", text="Valor")
        self.tree.column("Variable", width=130, anchor=tk.W)
        self.tree.column("Valor", width=140, anchor=tk.CENTER)

        filas_metricas = [
            ("Arquitectura", "ViT-3D (Late-Fusion)"),
            ("Explicabilidad", "Atención Multiventana"),
            ("Precisión Validada", "97.49%"),
            ("Filtro Señal", "EMA Asimétrico"),
            ("Resolución", "T=5, 224x224"),
        ]
        for fila in filas_metricas:
            self.tree.insert("", tk.END, values=fila)
        self.tree.pack(fill=tk.X)

        # Panel inferior: Gráfica Matplotlib
        frame_inferior = tk.Frame(self.root, bg="#ffffff", height=210, bd=1, relief=tk.GROOVE)
        frame_inferior.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(5, 10))
        frame_inferior.pack_propagate(False)

        self.fig, self.ax = plt.subplots(figsize=(11, 2.1), dpi=100)
        self.fig.patch.set_facecolor("#ffffff")
        self.ax.set_title("Varianza de Amenaza Espacio-Temporal (Señal Suavizada)", fontsize=10, fontweight="bold")
        self.ax.set_ylabel("Prob. Riesgo (%)", fontsize=9)
        self.ax.set_ylim(-5, 105)
        self.ax.set_xlim(0, 30)
        self.ax.grid(True, linestyle="-", alpha=0.3)
        (self.linea_riesgo,) = self.ax.plot([], [], color="#e11d48", linewidth=2.0)
        self.fig.tight_layout()

        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=frame_inferior)
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def cargar_video_archivo(self):
        ruta_inicial = os.path.join(BASE_DIR, "data", "raw")
        ruta = filedialog.askopenfilename(
            initialdir=ruta_inicial if os.path.exists(ruta_inicial) else BASE_DIR,
            title="Seleccionar Video (Dataset SCVD)",
            filetypes=[("Archivos de Video", "*.mp4 *.avi *.mkv *.mov")]
        )
        if not ruta:
            return

        self._detener_video()
        self.cap = cv2.VideoCapture(ruta)
        self.en_reproduccion = True
        self.pausado = False
        self.ultimo_tiempo_frame = time.time()
        self._procesar_siguiente_fotograma()

    def _detener_video(self):
        self.en_reproduccion = False
        self.pausado = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.frame_buffer.clear()
        self.ema_probs = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=120, varThreshold=36, detectShadows=False
        )
        self.tiempos_hist.clear()
        self.riesgo_hist.clear()
        self.tiempo_inicio = time.time()

    def alternar_pausa(self):
        if self.en_reproduccion:
            self.pausado = not self.pausado
            if not self.pausado:
                self.ultimo_tiempo_frame = time.time()
                self._procesar_siguiente_fotograma()

    def alternar_xai(self):
        self.mostrar_xai = not self.mostrar_xai
        etiqueta = "Ocultar Análisis XAI (Heatmap)" if self.mostrar_xai else "Ver Análisis XAI (Heatmap)"
        self.btn_xai.config(text=etiqueta)

    def _procesar_siguiente_fotograma(self):
        if not self.en_reproduccion or self.pausado or self.cap is None:
            return

        ret, frame_bgr = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.root.after(15, self._procesar_siguiente_fotograma)
            return

        ahora = time.time()
        dt = max(ahora - self.ultimo_tiempo_frame, 1e-5)
        self.fps_estimado = 0.85 * self.fps_estimado + 0.15 * (1.0 / dt)
        self.ultimo_tiempo_frame = ahora

        fg_mask = self.mog2.apply(frame_bgr)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.frame_buffer.append(frame_rgb)
        while len(self.frame_buffer) < self.seq_length:
            self.frame_buffer.append(frame_rgb)

        tensores = []
        for f in self.frame_buffer:
            try:
                t = self.transform(f)
            except TypeError:
                t = self.transform(Image.fromarray(f))
            tensores.append(t)

        clip_tensor = torch.stack(tensores).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(clip_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        for k in range(3):
            alpha = self.alpha_attack if probs[k] >= self.ema_probs[k] else self.alpha_decay
            self.ema_probs[k] = alpha * probs[k] + (1.0 - alpha) * self.ema_probs[k]
        self.ema_probs /= np.sum(self.ema_probs)

        clase_pred = int(np.argmax(self.ema_probs))
        certeza_max = float(self.ema_probs[clase_pred]) * 100.0
        riesgo_sostenido = float(self.ema_probs[1] + self.ema_probs[2]) * 100.0

        frame_mostrar = frame_bgr.copy()
        if self.mostrar_xai:
            frame_mostrar = self._aplicar_heatmap_xai(frame_mostrar, fg_mask)

        frame_mostrar = self._dibujar_hud_video(frame_mostrar, clase_pred, riesgo_sostenido)
        self._actualizar_panel_telemetria(clase_pred, certeza_max, riesgo_sostenido)
        self._mostrar_imagen_en_canvas(frame_mostrar)

        self.root.after(15, self._procesar_siguiente_fotograma)

    def _aplicar_heatmap_xai(self, frame_bgr, fg_mask):
        h, w, _ = frame_bgr.shape
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask_dilatada = cv2.dilate(fg_mask, kernel, iterations=2)
        mask_suave = cv2.GaussianBlur(mask_dilatada.astype(np.float32) / 255.0, (21, 21), 0)

        if self.ultimas_caracteristicas_espaciales is not None:
            feats = self.ultimas_caracteristicas_espaciales
            var_temp = torch.var(feats, dim=0).mean(dim=-1).reshape(14, 14).cpu().numpy()
            var_norm = (var_temp - var_temp.min()) / (var_temp.max() - var_temp.min() + 1e-6)
            mapa_vit = cv2.resize(var_norm, (w, h), interpolation=cv2.INTER_LINEAR)
            saliency = mapa_vit * mask_suave
        else:
            saliency = mask_suave

        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-6)
        heatmap_uint8 = np.uint8(255 * saliency)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        alfa = saliency[..., np.newaxis] * 0.55
        combinado = (
            frame_bgr.astype(np.float32) * (1.0 - alfa)
            + heatmap_color.astype(np.float32) * alfa
        )
        return np.clip(combinado, 0, 255).astype(np.uint8)

    def _dibujar_hud_video(self, frame_bgr, clase_pred, riesgo_sostenido):
        colores_bgr = {
            0: (34, 197, 94),
            1: (0, 165, 255),
            2: (38, 38, 220),
        }
        color = colores_bgr[clase_pred]
        cv2.circle(frame_bgr, (26, 36), 7, color, -1)
        cv2.putText(
            frame_bgr, self.classes[clase_pred], (42, 43),
            cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA
        )
        cv2.putText(
            frame_bgr, f"Riesgo Sostenido: {riesgo_sostenido:.1f}%", (42, 74),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA
        )
        return frame_bgr

    def _actualizar_panel_telemetria(self, clase_pred, certeza_max, riesgo_sostenido):
        colores_hex = {0: "#16a34a", 1: "#d97706", 2: "#dc2626"}
        color = colores_hex[clase_pred]

        self.lbl_estado.config(text=f"ESTADO: {self.classes[clase_pred]}", fg=color)
        self.lbl_certeza.config(text=f"Certeza (Softmax): {certeza_max:.1f}%")
        self.lbl_fps.config(text=f"Procesamiento: {int(round(self.fps_estimado))} FPS")

        t_actual = time.time() - self.tiempo_inicio
        self.tiempos_hist.append(t_actual)
        self.riesgo_hist.append(riesgo_sostenido)

        self.linea_riesgo.set_data(list(self.tiempos_hist), list(self.riesgo_hist))
        if t_actual > 30:
            self.ax.set_xlim(t_actual - 30, t_actual)
        else:
            self.ax.set_xlim(0, 30)

        self.canvas_plot.draw_idle()

    def _mostrar_imagen_en_canvas(self, frame_bgr):
        ancho_panel = max(self.lbl_video.winfo_width(), 640)
        alto_panel = max(self.lbl_video.winfo_height(), 480)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(frame_rgb)
        img_pil.thumbnail((ancho_panel, alto_panel), Image.Resampling.LANCZOS)

        img_tk = ImageTk.PhotoImage(image=img_pil)
        self.lbl_video.configure(image=img_tk, text="")
        self.lbl_video.image = img_tk

    def cerrar_aplicacion(self):
        self._detener_video()
        plt.close("all")
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = AppMonitoreoViT3D(root)
    root.mainloop()