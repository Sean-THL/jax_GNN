"""Export the actual browser 3D playback to a 1080p MP4 or previews."""
import argparse
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('reports/trials/11-24/corridor_flow/playback.html'))
    p.add_argument('--method',type=int,default=0,help='Index in the playback selector: 0=SVGD, 1=MPPI')
    p.add_argument('--output',type=Path,default=Path('reports/trials/11-24/corridor_flow/svgd_3d.mp4'))
    p.add_argument('--camera',choices=['group','passage','overview','fpv'],default='group',help='Camera framing for the exported video')
    p.add_argument('--fps',type=int,default=20,help='Video frames per second, 1–60; 30 recommended for presentation exports')
    p.add_argument('--preview',action='store_true',help='Export group, passage and first-person stills into --output directory')
    a=p.parse_args()
    if not 1<=a.fps<=60:p.error('fps must be between 1 and 60')
    chrome=shutil.which('google-chrome') or shutil.which('chromium')
    node=shutil.which('node');ffmpeg=shutil.which('ffmpeg')
    if not chrome or not node or (not ffmpeg and not a.preview):p.error('Chrome/Chromium, Node >=22 and FFmpeg are required')
    if not a.input.is_file():p.error(f'{a.input} does not exist')
    if not a.preview and a.output.exists():p.error('output exists; choose another filename')
    if a.preview:a.output.mkdir(parents=True,exist_ok=True)
    else:a.output.parent.mkdir(parents=True,exist_ok=True)
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    # Chrome helpers can briefly recreate profile files after the parent exits.
    # A cleanup race must not invalidate an otherwise completed export.
    with tempfile.TemporaryDirectory(prefix='corridor_render_',ignore_cleanup_errors=True) as temp:
        root=Path(temp);frames=a.output.resolve() if a.preview else root/'frames';frames.mkdir(exist_ok=True)
        with (root/'chrome.log').open('w') as log:
            browser=subprocess.Popen([chrome,'--headless','--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader','--no-first-run','--disable-extensions','--disable-background-networking',f'--user-data-dir={root/"profile"}',f'--remote-debugging-port={port}','--window-size=1920,1080','about:blank'],stdout=log,stderr=log)
            try:
                subprocess.run([node,str(Path(__file__).with_suffix('.mjs')),str(port),str(a.input.resolve()),str(a.method),str(frames),'preview' if a.preview else 'movie',str(a.fps),a.camera],check=True)
            finally:
                browser.terminate()
                try:browser.wait(timeout=10)
                except subprocess.TimeoutExpired:browser.kill();browser.wait()
        if not a.preview:
            subprocess.run([ffmpeg,'-v','error','-n','-framerate',str(a.fps),'-i',str(frames/'%05d.png'),'-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(a.output)],check=True)
    print(f'Created {a.output}',flush=True)


if __name__=='__main__':main()
