"""Private file-protocol Unity session. Every capture uses an unmarked actor."""
import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .runtime_paths import PLAYER


class UnitySession:
    def __init__(self, io, *, display=None, xvfb=None, player=PLAYER):
        self.io=Path(io).resolve()
        self.display=display
        self.xvfb=xvfb
        self.player=Path(player).resolve()
        self.sequence=0
        self.process=None
        self.display_process=None
        self.logs=[]

    def __enter__(self):
        self.io.mkdir(parents=True,exist_ok=False)
        # Bootstrap artwork is hidden by bare capture mode.
        image=np.full((256,256,3),(30,250,30),dtype=np.uint8)
        yy,xx=np.mgrid[:256,:256]
        image[(xx-127.5)**2+(yy-127.5)**2<(128*.72)**2]=(225,12,245)
        image[(xx-127.5)**2+(yy-127.5)**2<(128*.36)**2]=(245,240,10)
        for name in ("green_purple_cyan.png","wrong_circle.png"):
            if not cv2.imwrite(str(self.io/name),image):
                raise OSError("Cannot write bootstrap texture")
        env=os.environ.copy()
        for key in ("LD_LIBRARY_PATH","PYTHONPATH","MONO_PATH","AUTHOR_OUTPUT",
                    "OFFLINE_NAV_CHECK","OFFLINE_NAV_ROUTE"):
            env.pop(key,None)
        if self.xvfb:
            binary=shutil.which(self.xvfb) or self.xvfb
            number=next(n for n in range(140,190) if not Path(f"/tmp/.X11-unix/X{n}").exists())
            self.display=f":{number}"
            log=(self.io/"xvfb.log").open("w")
            self.logs.append(log)
            self.display_process=subprocess.Popen([binary,self.display,"-screen","0","800x600x24",
                                                    "-nolisten","tcp"],stdout=log,stderr=log)
            deadline=time.monotonic()+10
            while not Path(f"/tmp/.X11-unix/X{number}").exists():
                if self.display_process.poll() is not None or time.monotonic()>deadline:
                    self.close()
                    raise RuntimeError("Xvfb failed to start")
                time.sleep(.05)
        env.update(DISPLAY=self.display or env.get("DISPLAY",":0"),ROS_DOMAIN_ID="95",
                   OFFLINE_WEARABLE_TAG="17",OFFLINE_BADGE_SHAPE="GPC_CIRCLE",
                   OFFLINE_RENDER_ROOT=str(self.io))
        log=(self.io/"console.log").open("w")
        self.logs.append(log)
        try:
            self.process=subprocess.Popen([str(self.player),"-batchmode","-force-vulkan",
                                            "-screen-width","320","-screen-height","240",
                                            "-logFile",str(self.io/"unity.log")],
                                           cwd=self.player.parent,env=env,stdout=log,stderr=log)
            self.wait(lambda:(self.io/"ready").exists(),80)
        except BaseException:
            self.close()
            raise
        return self

    def wait(self, condition, timeout=30):
        deadline=time.monotonic()+timeout
        while not condition():
            if (self.io/"error.txt").exists():
                raise RuntimeError((self.io/"error.txt").read_text())
            if self.process.poll() is not None:
                raise RuntimeError(f"Unity exited with {self.process.returncode}")
            if time.monotonic()>deadline:
                raise TimeoutError("Unity file-protocol response timed out")
            time.sleep(.002)

    def geometry(self, positions, *, preserve_height=False):
        positions=np.asarray(positions,dtype=float)
        if positions.ndim!=2 or positions.shape[1]!=3 or not np.isfinite(positions).all():
            raise ValueError("Expected finite [N,3] positions")
        response=self.io/"geo.tmp"
        (self.io/"donegeo").unlink(missing_ok=True)
        rows=[]
        for i,p in enumerate(positions):
            values=[i,*p,p[2]] if preserve_height else [i,*p]
            rows.append(",".join(map(str,values)))
        temporary=self.io/"g.tmp"
        temporary.write_text("\n".join(rows))
        temporary.replace(self.io/"geometry.csv")
        self.wait(lambda:(self.io/"donegeo").exists(),60)
        result=np.loadtxt(response,delimiter=",",ndmin=2)
        (self.io/"donegeo").unlink()
        if result.shape!=(len(positions),5) or not np.array_equal(result[:,0],np.arange(len(positions))):
            raise ValueError("Geometry response shape or request index mismatch")
        # Returned columns: position_z, floor_query_valid, body_hit, margin_hit.
        return result[:,1:]

    def capture(self, camera, quaternion_unity_xyzw, actor_root, actor_heading,
                phase, speed, *, mode='bare'):
        if mode not in ("bare","empty"):
            raise ValueError("Capture mode must be bare or empty")
        self.sequence+=1
        values=[self.sequence,*camera,0,*actor_root,actor_heading,phase,speed,
                *quaternion_unity_xyzw,mode]
        temporary=self.io/"request.tmp"
        temporary.write_text(",".join(map(str,values)))
        temporary.replace(self.io/"request")
        self.wait(lambda:(self.io/"response").exists()
                  and (self.io/"response").read_text().strip()==str(self.sequence))
        rgb=cv2.imread(str(self.io/"rgb.jpg"))
        depth=cv2.imread(str(self.io/"depth.png"),cv2.IMREAD_UNCHANGED)
        meta=np.loadtxt(self.io/"frame_meta.csv",delimiter=",")
        if rgb is None or depth is None or depth.dtype!=np.uint16:
            raise ValueError("Missing or invalid RGB-D response")
        if int(meta[0])!=self.sequence or meta[1]!=meta[2]:
            raise ValueError("Camera exposure metadata mismatch")
        if np.linalg.norm(meta[3:6]-camera)>.001:
            raise ValueError("Rendered camera differs from requested camera")
        from scipy.spatial.transform import Rotation
        from .camera_pose import UNITY_FROM_ROS
        rotation=UNITY_FROM_ROS.T@Rotation.from_quat(quaternion_unity_xyzw).as_matrix()@UNITY_FROM_ROS
        if np.linalg.norm(meta[18:21]-rotation[:,0])>1e-4 or np.linalg.norm(meta[21:24]-rotation[:,2])>1e-4:
            raise ValueError("Rendered orientation differs from requested orientation")
        return rgb,depth,meta

    def close(self):
        if self.io.exists():
            (self.io/"stop").touch()
        for process in (self.process,self.display_process):
            if process is None or process.poll() is not None:
                continue
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        for log in self.logs:
            log.close()

    def __exit__(self,*args):
        self.close()
