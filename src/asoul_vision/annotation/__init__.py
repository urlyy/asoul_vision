"""Review storage and migration are usable without Qt or inference dependencies."""

from pathlib import Path

from .migration import migrate_legacy

__all__ = ["migrate_legacy", "run"]


def run(dataset: Path) -> int:
    from contextlib import closing

    from PySide6.QtWidgets import QApplication

    from .dataset import Store
    from .review_gui import ReviewWindow

    app = QApplication.instance() or QApplication([])
    with closing(Store(Path(dataset) / "review" / "labels.sqlite3", dataset=dataset)) as store:
        window = ReviewWindow(store)
        window.show()
        return app.exec()
