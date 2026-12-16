# CloudRestore — Original Gemini Canvas
Original TSX retained as original_gemini.tsx. src/App.tsx uses its original Three.js scene and layout with live Flask inference.

Windows PowerShell, from this folder:
```powershell
$env:Path += ";C:\Program Files\nodejs"
npm.cmd install
npm.cmd run build
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```
Open http://127.0.0.1:8501. No retraining. Four real EuroSAT gallery samples; models trained on synthetic clouds. Automatic masks are experimental. Export follows selected view. Original fullscreen toggle retained; zoom/pan not added. Browser and live inference not verified.
