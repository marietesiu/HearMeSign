ASL_CLIPS_FOLDER: str = "asl_clips"
PORT: int = 8132

# Below this confidence the app says it is not sure instead of naming a word.
CONF_THRESHOLD: float = 0.45
# Fine-tune the keypoint model automatically after this many new recordings (0 = only
# when "Fine-tune" is pressed in the Dev Panel).
AUTO_RETRAIN_AFTER: int = 20
# The original training data (~/Claude/ASL pipeline). train_from_feedback.py mixes some
# of it in so fine-tuning does not forget, and checks the result on its validation split.
ASL_DATA_DIR: str = "~/data/ASL_work"

# Leave these empty — web_bridge.py fills them in at runtime
CLOUDFARE_TUNNEL: str = ""
PUBLIC_URL: str = ""
