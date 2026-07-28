from moviepy.editor import VideoFileClip
from PIL import Image
import os
from tqdm import tqdm

def get_frames(video_path,target_path,width,height):
    clip = VideoFileClip(video_path, target_resolution=(width,height), resize_algorithm='bilinear')
    os.makedirs(target_path, exist_ok=True)

    for i, frame in enumerate(clip.iter_frames()):
        if i % 3 == 0 and i != 24:
            im = Image.fromarray(frame)
            im.save(target_path + "/%07d.jpg" % i)
    return

videopath_root = '/mnt/afs/share/HN_Projs/DATASETS/HCP_preprocessed/Stumuli_videos/'
frames_save_root = '/mnt/afs/share/HN_Projs/DATASETS/HCP_preprocessed/video_frames/'
os.makedirs("/mnt/afs/share/HN_Projs/DATASETS/HCP_preprocessed/video_frames/", exist_ok=True)
for i in tqdm(range(3040)):
    video_path = videopath_root + 'clip_{}.mp4'.format(i+1)
    frame_path = frames_save_root + 'video{}_frames'.format(i+1)
    get_frames(video_path, frame_path, 512, 512)


