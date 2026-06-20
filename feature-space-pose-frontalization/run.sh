python3 inference_video.py \
    --video_input   /media/edabk/edabk1_500gb/Bocchi/PTZ/app/recordings/ptz_recording_20260224_164852.mp4 \
    --video_output  output.mp4 \
    --gallery_dir   /media/edabk/edabk1_500gb/Bocchi/Face_Recognition/feature-space-pose-frontalization/gallery \
    --model_config_file ./config/model_config.yaml \
    --model_path    /media/edabk/edabk1_500gb/Bocchi/Face_Recognition/feature-space-pose-frontalization/fine-tuning.pt \
    --hopenet_path  /media/edabk/edabk1_500gb/Bocchi/Face_Recognition/feature-space-pose-frontalization/hopenet_robust_alpha1.pkl \
    --device        cuda:0
