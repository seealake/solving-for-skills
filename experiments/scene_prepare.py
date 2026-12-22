"""Extract Scene events, phase windows, and shared request targets."""
from experiments.scene_events import prepare_scene
from experiments.scene_segments import prepare as prepare_segments
from experiments.scene_data import prepare as prepare_requests


if __name__ == '__main__':
    prepare_scene('scene-play-v0')
    prepare_segments()
    prepare_requests()
