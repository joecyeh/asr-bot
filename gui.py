"""
ASR Bot — GUI 入口。

提供簡單的 tkinter 介面，讓使用者選擇音檔並轉錄為文字。
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path


def get_base_path() -> str:
    """取得執行檔或腳本的基礎路徑（相容 PyInstaller 打包）。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def get_model_path() -> str:
    """取得模型路徑。"""
    base = get_base_path()
    model_dir = os.path.join(base, "models", "Breeze-ASR-25")
    if os.path.isdir(model_dir):
        return model_dir
    return ""


def setup_ffmpeg():
    """設定打包內的 ffmpeg 路徑。"""
    base = get_base_path()
    ffmpeg_dir = os.path.join(base, "ffmpeg")
    ffmpeg_exe = os.path.join(ffmpeg_dir, "ffmpeg.exe")
    ffprobe_exe = os.path.join(ffmpeg_dir, "ffprobe.exe")

    if os.path.isfile(ffmpeg_exe):
        from pydub import AudioSegment
        AudioSegment.converter = ffmpeg_exe
        if os.path.isfile(ffprobe_exe):
            AudioSegment.ffprobe = ffprobe_exe


# 支援的音檔格式（與 audio_utils.SUPPORTED_EXTENSIONS 一致）
AUDIO_FILETYPES = [
    ("音訊檔案", "*.m4a *.mp3 *.ogg *.oga *.flac *.wav *.wma *.aac *.opus"),
    ("所有檔案", "*.*"),
]


class ASRApp:
    """ASR 語音轉文字 GUI 應用程式。"""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("ASR 語音轉文字工具")
        self.root.geometry("600x500")
        self.root.resizable(True, True)

        self._model = None
        self._config = None
        self._is_running = False

        self._build_ui()

    def _build_ui(self):
        """建立 UI 元件。"""
        main_frame = ttk.Frame(self.root, padding=15)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # --- 輸入音檔 ---
        input_frame = ttk.LabelFrame(main_frame, text="輸入音檔", padding=10)
        input_frame.pack(fill=tk.X, pady=(0, 10))

        input_row = ttk.Frame(input_frame)
        input_row.pack(fill=tk.X)

        self.input_var = tk.StringVar()
        input_entry = ttk.Entry(input_row, textvariable=self.input_var, state="readonly")
        input_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))

        input_btn = ttk.Button(input_row, text="瀏覽...", command=self._browse_input)
        input_btn.pack(side=tk.RIGHT)

        # --- 輸出路徑 ---
        output_frame = ttk.LabelFrame(main_frame, text="輸出路徑", padding=10)
        output_frame.pack(fill=tk.X, pady=(0, 10))

        output_row = ttk.Frame(output_frame)
        output_row.pack(fill=tk.X)

        self.output_var = tk.StringVar()
        self.output_entry = ttk.Entry(output_row, textvariable=self.output_var)
        self.output_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))

        output_btn = ttk.Button(output_row, text="瀏覽...", command=self._browse_output)
        output_btn.pack(side=tk.RIGHT)

        # --- 開始轉錄按鈕 ---
        self.start_btn = ttk.Button(
            main_frame, text="開始轉錄", command=self._start_transcribe
        )
        self.start_btn.pack(fill=tk.X, pady=(0, 10))

        # --- 狀態列 ---
        self.status_var = tk.StringVar(value="就緒")
        status_label = ttk.Label(main_frame, textvariable=self.status_var, foreground="gray")
        status_label.pack(fill=tk.X, pady=(0, 5))

        # --- 結果預覽區 ---
        result_frame = ttk.LabelFrame(main_frame, text="轉錄結果", padding=10)
        result_frame.pack(fill=tk.BOTH, expand=True)

        self.result_text = tk.Text(result_frame, wrap=tk.WORD, state=tk.DISABLED)
        scrollbar = ttk.Scrollbar(result_frame, orient=tk.VERTICAL, command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=scrollbar.set)

        self.result_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def _browse_input(self):
        """開啟檔案對話框選擇輸入音檔。"""
        path = filedialog.askopenfilename(
            title="選擇音訊檔案",
            filetypes=AUDIO_FILETYPES,
        )
        if path:
            self.input_var.set(path)
            # 自動填入輸出路徑
            stem = Path(path).stem
            parent = Path(path).parent
            self.output_var.set(str(parent / f"{stem}.txt"))

    def _browse_output(self):
        """開啟存檔對話框選擇輸出路徑。"""
        path = filedialog.asksaveasfilename(
            title="選擇輸出路徑",
            defaultextension=".txt",
            filetypes=[("文字檔案", "*.txt"), ("所有檔案", "*.*")],
        )
        if path:
            self.output_var.set(path)

    def _set_status(self, msg: str):
        """更新狀態列（執行緒安全）。"""
        self.root.after(0, lambda: self.status_var.set(msg))

    def _set_result(self, text: str):
        """更新結果預覽區（執行緒安全）。"""
        def _update():
            self.result_text.configure(state=tk.NORMAL)
            self.result_text.delete("1.0", tk.END)
            self.result_text.insert(tk.END, text)
            self.result_text.configure(state=tk.DISABLED)
        self.root.after(0, _update)

    def _set_running(self, running: bool):
        """切換執行狀態（執行緒安全）。"""
        def _update():
            self._is_running = running
            self.start_btn.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.root.after(0, _update)

    def _start_transcribe(self):
        """開始轉錄（在背景執行緒執行）。"""
        input_path = self.input_var.get().strip()
        output_path = self.output_var.get().strip()

        if not input_path:
            messagebox.showwarning("提示", "請先選擇輸入音檔")
            return
        if not os.path.isfile(input_path):
            messagebox.showerror("錯誤", f"找不到檔案：{input_path}")
            return
        if not output_path:
            messagebox.showwarning("提示", "請先設定輸出路徑")
            return

        self._set_running(True)
        self._set_result("")

        thread = threading.Thread(
            target=self._transcribe_worker,
            args=(input_path, output_path),
            daemon=True,
        )
        thread.start()

    def _transcribe_worker(self, input_path: str, output_path: str):
        """背景轉錄工作（在子執行緒執行）。"""
        try:
            # 延遲 import，加速 GUI 啟動
            import warnings
            os.environ["TRANSFORMERS_VERBOSITY"] = "error"
            warnings.filterwarnings("ignore", message=".*TRANSFORMERS_CACHE.*")
            warnings.filterwarnings("ignore", message=".*pad_token_id.*")
            warnings.filterwarnings("ignore", message=".*TensorFloat-32.*")
            warnings.filterwarnings("ignore", message=".*std\\(\\): degrees of freedom.*")

            from src.config import create_gui_config
            from src.asr_model import load_model
            from src.transcriber import transcribe_file

            # 載入模型（首次）
            if self._model is None:
                self._set_status("載入模型中...（首次啟動較慢，請稍候）")
                self._config = create_gui_config()

                # 設定本地模型路徑
                model_path = get_model_path()
                if model_path:
                    self._config.breeze_model_path = model_path

                self._model = load_model(self._config)

            # 轉錄
            self._set_status("轉錄中...")
            result = transcribe_file(self._model, input_path, self._config)

            if not result.text.strip():
                self._set_status("未偵測到語音內容")
                self._set_running(False)
                return

            output_text = result.formatted_text or result.text

            # 存檔
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(output_text)

            self._set_status(f"完成！逐字稿已儲存至：{output_path}")
            self._set_result(output_text)

        except Exception as e:
            self._set_status(f"錯誤：{e}")
            self.root.after(0, lambda: messagebox.showerror("轉錄失敗", str(e)))

        finally:
            self._set_running(False)


def main():
    setup_ffmpeg()
    root = tk.Tk()
    ASRApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
