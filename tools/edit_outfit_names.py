"""Edit outfit names and synchronize the local desktop runtimes and gallery."""
import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

from build_site import build, outfit_route


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "site/media/catalog.json"


def read(path):
    return json.loads(path.read_text("utf8"))


def write(path, value, *, compact=False):
    tmp = path.with_suffix(".rename-tmp")
    options = {"separators": (",", ":")} if compact else {"indent": 2}
    tmp.write_text(json.dumps(value, ensure_ascii=False, **options) + "\n", encoding="utf8")
    tmp.replace(path)


def manifests():
    paths = [ROOT / "dataset/outfits.json", ROOT / "desktop/bundle/dataset/outfits.json"]
    paths.extend(ROOT.glob("desktop/target/**/release/runtime/dataset/outfits.json"))
    paths.extend(ROOT.glob("dist/*/runtime/dataset/outfits.json"))
    return [p for p in paths if p.is_file()]


def rename_outfit(outfit_id, name):
    catalog = read(CATALOG)
    items = {item["id"]: item for item in catalog["outfits"]}
    items[outfit_id]["name"] = name
    routes = [outfit_route(item).casefold() for item in items.values()]
    if len(routes) != len(set(routes)):
        raise ValueError("同一成员下已有生成相同图鉴地址的衣名")
    names = {key: item["name"] for key,item in items.items()}
    for path in manifests():
        data = read(path)
        for item in data:
            if item["id"] in names:
                item["name"] = names[item["id"]]
        write(path, data)
    write(CATALOG, catalog, compact=True)
    build(ROOT / "dist/site")


def main():
    window = tk.Tk()
    window.title("服装名称编辑")
    window.geometry("630x460")
    frame = ttk.Frame(window, padding=14)
    frame.pack(fill="both", expand=True)
    query, text = tk.StringVar(), tk.StringVar()
    ttk.Label(frame, text="搜索衣名、成员或衣款 ID").pack(anchor="w")
    ttk.Entry(frame, textvariable=query).pack(fill="x", pady=(3,8))
    listing = tk.Listbox(frame, exportselection=False)
    listing.pack(fill="both", expand=True)
    ttk.Label(frame, text="新名称").pack(anchor="w", pady=(8,0))
    ttk.Entry(frame, textvariable=text).pack(fill="x")
    visible = []
    members = dict(bella="贝拉", diana="嘉然", eileen="乃琳", fiona="心宜", gladys="思诺")

    def refresh(*_):
        listing.delete(0, tk.END)
        visible.clear()
        for item in read(CATALOG)["outfits"]:
            line = f'{members.get(item["member"], item["member"])} · {item["name"]}  {item["id"]}'
            if query.get().strip().casefold() in line.casefold():
                visible.append(item)
                listing.insert(tk.END, line)

    def select(_):
        if listing.curselection():
            text.set(visible[listing.curselection()[0]]["name"])

    def save():
        if not listing.curselection() or not text.get().strip():
            messagebox.showerror("无法保存", "请选择衣款并填写名称。")
            return
        try:
            rename_outfit(visible[listing.curselection()[0]]["id"], text.get().strip())
        except (OSError, ValueError) as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        refresh()
        messagebox.showinfo("已保存到本地",
                            "本地图鉴刷新后生效，桌面 App 重启后读取新名称。"
                            "下次构建和发布会使用保存后的名称。")

    listing.bind("<<ListboxSelect>>", select)
    query.trace_add("write", refresh)
    ttk.Button(frame, text="保存到本地", command=save).pack(anchor="e", pady=(10,0))
    refresh()
    window.mainloop()


if __name__ == "__main__":
    main()
