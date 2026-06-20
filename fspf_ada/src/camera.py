"""Camera connection and frame capture."""


class Camera:
    def __init__(self, source=0):
        self.source = source

    def read(self):
        """Read a frame from the camera source."""
        raise NotImplementedError("Implement camera capture logic here")
