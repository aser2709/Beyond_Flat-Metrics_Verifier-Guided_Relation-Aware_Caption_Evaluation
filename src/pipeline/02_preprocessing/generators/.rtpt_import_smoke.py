from rtpt.rtpt import RTPT

tracker = RTPT(
    name_initials="HF",
    experiment_name="docker_import",
    max_iterations=2,
)

tracker.start()
tracker.step(subtitle="one")
tracker.step(subtitle="two")

assert tracker.current_iteration == 2

print("VENDORED_RTPT_IMPORT=PASSED")
