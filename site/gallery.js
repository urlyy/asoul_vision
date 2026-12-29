const names = {
  bella: "贝拉kira", diana: "嘉然今天吃什么", eileen: "乃琳Queen",
  fiona: "心宜不是心仪", gladys: "思诺snow",
};
const memberUploaders = new Set(Object.values(names));
const themeColors = {bella:"#DB7D74",diana:"#E799B0",eileen:"#576690",fiona:"#C93773",gladys:"#7252C0"};
const main = document.querySelector("main");
const format = new Intl.NumberFormat("zh-CN");
const assetVersion = new URL(document.currentScript.src).search;
const node = (tag, text) => {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
};

function chart(outfits) {
  const figure = node("figure");
  figure.className = "chart";
  figure.setAttribute("aria-label", "每位成员各款服装的人物图数，使用左右方向键浏览");

  const header = node("div");
  header.className = "chart-header";
  const yLabel = node("span", "图片数（张）");
  const memberNav = node("div");
  memberNav.className = "chart-members";
  memberNav.setAttribute("role", "group");
  memberNav.setAttribute("aria-label", "定位成员");
  header.append(yLabel, memberNav);

  const frame = node("div");
  frame.className = "chart-frame";
  const scale = node("div");
  scale.className = "chart-scale";
  const viewport = node("div");
  viewport.className = "chart-viewport";
  const plot = node("div");
  plot.className = "plot";
  const tooltip = node("div");
  tooltip.className = "chart-tooltip";
  tooltip.setAttribute("aria-hidden", "true");
  tooltip.hidden = true;
  viewport.append(plot);
  frame.append(scale, viewport);
  figure.append(header, frame, node("figcaption", "成员 × 服装"), tooltip);

  const memberOrder = Object.keys(names);
  const ordered = [...outfits].sort((a, b) =>
    memberOrder.indexOf(a.member) - memberOrder.indexOf(b.member)
      || b.count - a.count
      || a.name.localeCompare(b.name, "zh-CN")
  );
  const max = Math.max(1, ...ordered.map(item => item.count));
  const target = max / 5;
  const magnitude = 10 ** Math.floor(Math.log10(target));
  const step = Math.max(1, [1, 2, 2.5, 5, 10].reduce((best, n) =>
    Math.abs(n * magnitude - target) < Math.abs(best * magnitude - target) ? n : best
  ) * magnitude);
  const divisions = Math.ceil(max / step);
  const ceiling = divisions * step;
  plot.style.setProperty("--divisions", divisions);
  for (let i = 0; i <= divisions; i++) {
    const tick = node("span", format.format((divisions - i) * step));
    tick.style.top = (100 * i / divisions) + "%";
    scale.append(tick);
  }

  let active;
  function show(button) {
    if (active) active.classList.remove("is-highlighted");
    active = button;
    button.classList.add("is-highlighted");
    tooltip.textContent = button.getAttribute("aria-label");
    tooltip.hidden = false;

    const bounds = figure.getBoundingClientRect();
    const bar = button.querySelector(".bar-fill").getBoundingClientRect();
    const center = bar.left - bounds.left + bar.width / 2;
    const half = tooltip.offsetWidth / 2;
    tooltip.style.left = Math.max(half, Math.min(center, bounds.width - half)) + "px";
    tooltip.style.top = Math.max(0, bar.top - bounds.top - tooltip.offsetHeight - 8) + "px";
  }
  function hide() {
    if (active) active.classList.remove("is-highlighted");
    active = undefined;
    tooltip.hidden = true;
  }

  const groups = new Map();
  const buttons = ordered.map((item, i) => {
    const button = node("button");
    button.type = "button";
    button.className = "chart-bar";
    if (!groups.has(item.member)) {
      groups.set(item.member, button);
      if (i > 0) button.classList.add("member-start");
    }
    button.tabIndex = i === 0 ? 0 : -1;
    button.setAttribute("aria-label", names[item.member] + " × " + item.name + " · " + format.format(item.count) + " 张");
    const track = node("span");
    track.className = "bar-track";
    const bar = node("span");
    bar.style.setProperty("--height", (100 * item.count / ceiling) + "%");
    bar.style.setProperty("--theme", themeColors[item.member]);
    bar.className = item.count ? "bar-fill" : "bar-fill zero";
    track.append(bar);
    const label = node("span", item.name);
    label.className = "bar-label";
    label.setAttribute("aria-hidden", "true");
    button.append(track, label);
    button.onpointerenter = event => { if (event.pointerType === "mouse") show(button); };
    button.onclick = () => show(button);
    button.onfocus = () => show(button);
    button.onblur = hide;
    plot.append(button);
    return button;
  });
  const jumpButtons = new Map();
  const entries = [...groups];
  let current;
  let jumping = false;
  function markMember(member) {
    if (member === current) return;
    current = member;
    for (const [id, button] of jumpButtons) {
      if (id === member) button.setAttribute("aria-current", "true");
      else button.removeAttribute("aria-current");
    }
  }
  // 成员指示跟随图表左边缘。最后一组常常滚不到左边缘（scrollLeft 会被夹在
  // 最大值），按「起点 <= scrollLeft」推断就会误判成前一个成员（点「思诺」
  // 却点亮「心宜」），所以取起点离左边缘最近的一组。
  function memberAtEdge() {
    const left = viewport.scrollLeft;
    return entries.reduce((best, entry) =>
      Math.abs(entry[1].offsetLeft - left) < Math.abs(best[1].offsetLeft - left) ? entry : best
    )[0];
  }
  for (const [member, start] of groups) {
    const button = node("button", names[member]);
    button.type = "button";
    button.style.setProperty("--theme", themeColors[member]);
    button.onclick = () => {
      hide();
      markMember(member);
      // 点击带来的这次滚动由成员按钮决定高亮，不要再按滚动位置回推。
      const before = viewport.scrollLeft;
      viewport.scrollLeft = start.offsetLeft;
      jumping = viewport.scrollLeft !== before;
    };
    jumpButtons.set(member, button);
    memberNav.append(button);
  }
  markMember(entries[0][0]);
  plot.addEventListener("pointerleave", event => {
    // 触屏抬手也会触发 pointerleave，别把刚点出来的数值提示收起。
    if (event.pointerType && event.pointerType !== "mouse") return;
    if (buttons.includes(document.activeElement)) show(document.activeElement);
    else hide();
  });
  figure.addEventListener("pointerdown", event => {
    if (event.pointerType === "touch" && !event.target.closest(".chart-bar")) hide();
  }, true);
  plot.addEventListener("keydown", event => {
    const index = buttons.indexOf(document.activeElement);
    if (index < 0) return;
    if (event.key === "Escape") { hide(); return; }
    const targets = {ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: buttons.length - 1};
    if (!Object.hasOwn(targets, event.key)) return;
    event.preventDefault();
    const next = Math.max(0, Math.min(targets[event.key], buttons.length - 1));
    buttons[index].tabIndex = -1;
    buttons[next].tabIndex = 0;
    buttons[next].focus();
  });
  viewport.addEventListener("wheel", event => {
    // 保留触控板横滑、Shift 横滚和浏览器缩放。到达边缘后让页面继续滚动。
    if (event.ctrlKey || event.shiftKey || Math.abs(event.deltaX) >= Math.abs(event.deltaY)) return;
    const unit = event.deltaMode === WheelEvent.DOM_DELTA_PAGE ? viewport.clientWidth
      : event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16 : 1;
    const before = viewport.scrollLeft;
    viewport.scrollLeft += event.deltaY * unit;
    if (viewport.scrollLeft !== before) event.preventDefault();
  }, { passive: false });
  viewport.addEventListener("scroll", () => {
    if (jumping) {
      jumping = false;
    } else {
      markMember(memberAtEdge());
    }
    if (active) {
      const visible = viewport.getBoundingClientRect();
      const bar = active.getBoundingClientRect();
      if (bar.right <= visible.left || bar.left >= visible.right) hide();
      else show(active);
    }
  });
  return figure;
}

const home = document.querySelector("#home");
const dataset = document.querySelector("#dataset");
const gallery = document.querySelector("#gallery");
const videos = document.querySelector("#videos");
const recordings = document.querySelector("#recordings");
const sections = [home, dataset, gallery, videos, recordings];
const outfitById = new Map();
let archive;
const order = new Intl.Collator("zh-CN", {numeric: true});
const siteRoot = new URL(".", document.baseURI);
let pending;

function plainClick(event) {
  return !event.button && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey;
}

function setPreview(image, outfit) {
  image.classList.toggle("missing-preview", !outfit.preview);
  image.src = (outfit.preview ? "media/" + outfit.preview : "logo.png") + assetVersion;
}

function addCollection(member, outfits) {
  const section = node("section");
  section.id = member;
  section.style.setProperty("--theme", themeColors[member]);
  const list = node("ul");
  for (const outfit of outfits) {
    const item = node("li");
    const portrait = node("img");
    portrait.width = 320;
    portrait.height = 360;
    portrait.alt = "";
    portrait.loading = "lazy";
    setPreview(portrait, outfit);
    const link = node("a");
    link.href = encodeURIComponent(outfit.route) + "/";
    link.setAttribute("aria-label", names[member] + " · " + outfit.name);
    link.addEventListener("click", event => {
      if (!plainClick(event)) return;
      event.preventDefault();
      history.replaceState({galleryTop: main.scrollTop}, "");
      history.pushState({outfit: outfit.id}, "", link.href);
      showVideos(outfit);
    });
    link.append(portrait, outfit.name);
    if (outfit.video_count) {
      const count = outfit.video_count + " 场录播";
      link.append(node("small", count));
      link.setAttribute("aria-label", link.getAttribute("aria-label") + "，" + count);
    }
    item.append(link);
    list.append(item);
  }
  section.append(node("h2", names[member]), list);
  gallery.append(section);
}

function recordingLink(bvid, point) {
  const link = node("a");
  const url = new URL("https://www.bilibili.com/video/" + bvid + "/");
  if (point) {
    const [part, seconds] = point;
    if (part > 1) url.searchParams.set("p", part);
    url.searchParams.set("t", seconds);
    // Bilibili's mobile handoff uses milliseconds, while the web player uses seconds.
    url.searchParams.set("start_progress", seconds * 1000);
  }
  link.href = url.href;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  return link;
}

function pointLabel([part, seconds]) {
  const clock = [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
    .map(n => String(n).padStart(2, "0")).join(":");
  return "P" + part + " · " + clock;
}

function videoCard(record, inArchive = false) {
  const card = node("li");
  const point = record.part ? [record.part, record.seconds] : null;
  const link = inArchive ? node("a") : recordingLink(record.bvid, point);
  card.append(link);
  if (inArchive) {
    link.href = "#recordings/" + record.bvid;
    const count = node("span", Object.keys(record.outfits).length + " 款 ›");
    count.className = "video-point";
    link.append(count);
    link.onclick = event => {
      if (!plainClick(event)) return;
      event.preventDefault();
      history.replaceState({archiveTop: main.scrollTop}, "");
      history.pushState({fromArchive: true}, "", link.href);
      navigate();
    };
  } else if (point) {
    const badge = recordingLink(record.bvid, point);
    badge.textContent = pointLabel(point);
    badge.className = "video-point";
    badge.title = "点击跳到这款服装的截图位置";
    card.append(badge);
  }
  const title = node("span");
  title.className = "video-title";
  title.title = record.title;
  // 结尾的短标签整体换行，避免只剩一个字和右括号。
  const tag = record.title.match(/【[^【】]{1,8}】$/);
  if (tag) title.append(record.title.slice(0, tag.index), node("span", tag[0]));
  else title.textContent = record.title;
  link.prepend(title);

  const info = node("div");
  info.className = "video-meta";
  const [year, month, day] = record.date.slice(0, 10).split("-");
  const time = node("time", year + "年" + Number(month) + "月" + Number(day) + "日");
  time.dateTime = record.date.slice(0, 10);
  if (memberUploaders.has(record.up)) info.append(node("span", record.up), " · ");
  info.append(time);
  link.append(info);
  return card;
}

function showVideos(item) {
  pending?.abort();
  for (const section of sections) section.hidden = section !== videos;
  main.scrollTop = 0;
  document.querySelector('nav a[href="#gallery"]').setAttribute("aria-current", "page");
  // 从图鉴进入时复用历史记录里的滚动位置，独立打开时使用普通链接。
  videos.querySelector(".gallery-back").onclick = event => {
    if (plainClick(event) && (history.state?.outfit || document.referrer === siteRoot.href) && history.length > 1) {
      event.preventDefault();
      history.back();
    }
  };
  const count = item.video_count;
  document.title = names[item.member] + " · " + item.name + " | asoul_vision";
  videos.style.setProperty("--theme", themeColors[item.member]);
  setPreview(videos.querySelector("header img"), item);
  videos.querySelector("h1").textContent = item.name;
  videos.querySelector("header p").textContent = names[item.member] + " · " + count + " 场录播";
  const grid = videos.querySelector(".video-grid");
  const pager = videos.querySelector("#pager");
  grid.replaceChildren();
  pager.hidden = true;
  if (!count) {
    videos.querySelector(".empty").textContent = "暂未收录这款衣服的录播。";
    videos.querySelector(".empty").hidden = false;
    return;
  }
  const pages = Math.ceil(count / Number(pager.dataset.pageSize));
  const requested = Number(new URLSearchParams(location.search).get("page"));
  let page = Math.min(pages, Math.max(1, Math.floor(requested) || 1));
  function renderVideoPager() {
    renderPager(pager, page, pages, n => {
      const url = new URL(location.href);
      url.searchParams.set("page", n);
      return url.href;
    }, loadPage);
  }
  async function loadPage(target) {
    pending?.abort();
    const controller = new AbortController();
    pending = controller;
    const message = videos.querySelector(".empty");
    message.hidden = false;
    message.textContent = "加载中…";
    try {
      const response = await fetch("media/videos/" + item.id + "/" + target + ".json" + assetVersion,
        {signal: controller.signal});
      if (!response.ok) throw Error("录播加载失败");
      const records = await response.json();
      if (controller.signal.aborted) return;
      if (!records.length) throw Error("录播列表为空");
      grid.replaceChildren(...records.map(record => videoCard(record)));
      message.hidden = true;
      if (target !== page) {
        page = target;
        main.scrollTop = 0;
        // 翻页不增加历史记录，返回时仍能直接回到图鉴。
        const url = new URL(location.href);
        url.searchParams.set("page", page);
        history.replaceState(history.state, "", url);
        renderVideoPager();
      }
    } catch {
      if (controller.signal.aborted) return;
      const retry = node("button", "加载失败，点击重试");
      retry.onclick = () => loadPage(target);
      message.replaceChildren(retry);
    }
  }
  renderVideoPager();
  loadPage(page);
}

function renderPager(pager, page, pages, href, loadPage) {
  pager.replaceChildren();
  pager.hidden = pages <= 1;
  if (pages <= 1) return;
  const numbers = node("span");
  numbers.className = "page-numbers";
  function addPage(n, text, label) {
    const link = node("a", text);
    link.href = href(n);
    if (label) {
      link.title = label;
      link.setAttribute("aria-label", label);
    }
    if (n === page) link.setAttribute("aria-current", "page");
    if (loadPage) link.onclick = event => {
      if (!plainClick(event)) return;
      event.preventDefault();
      if (n !== page) loadPage(n);
    };
    if (text === "上一页" || text === "下一页") {
      link.rel = n < page ? "prev" : "next";
      pager.append(link);
    } else numbers.append(link);
  }
  if (page > 1) addPage(page - 1, "上一页");
  pager.append(numbers);
  const first = Math.max(2, Math.min(page - 1, pages - 3));
  const last = Math.min(pages - 1, first + 2);
  for (let n = 1; n <= pages; n++) {
    if (n === 1 || n === pages || (n >= first && n <= last)) addPage(n, n);
    else if (n === first - 1 || n === last + 1) {
      const target = n < page ? Math.max(2, page - 5) : Math.min(pages - 1, page + 5);
      if (n === 2 || n === pages - 1) addPage(n, n);
      else addPage(target, "…", "跳到第" + target + "页");
    }
  }
  if (page < pages) addPage(page + 1, "下一页");
  if (pages <= 5) return;
  const jump = node("form");
  jump.className = "page-jump";
  const input = node("input");
  input.type = "number";
  input.inputMode = "numeric";
  input.min = 1;
  input.max = pages;
  input.required = true;
  input.value = page;
  input.setAttribute("aria-label", "目标页码，共" + pages + "页");
  input.onfocus = () => input.select();
  const submit = node("button", "跳转");
  submit.type = "submit";
  jump.append(node("span", "到第"), input, node("span", "页"), submit);
  jump.onsubmit = event => {
    event.preventDefault();
    const target = input.valueAsNumber;
    if (target === page) return;
    if (loadPage) loadPage(target);
    else location.href = href(target);
  };
  pager.append(jump);
}

function showRecording(record, page) {
  const back = node("a", "← 返回录播清单");
  back.className = "gallery-back";
  back.href = "#recordings/" + page;
  back.onclick = event => {
    if (!plainClick(event) || !history.state?.fromArchive) return;
    event.preventDefault();
    history.back();
  };
  const heading = node("h1");
  const title = recordingLink(record.bvid);
  title.textContent = record.title;
  title.title = "在新标签页打开录播";
  heading.append(title);
  const entries = Object.entries(record.outfits).sort(([, a], [, b]) => {
    if (!a || !b) return Number(!a) - Number(!b);
    return a[0] - b[0] || a[1] - b[1];
  });
  const list = node("ul");
  list.className = "recording-outfits";
  for (const [id, point] of entries) {
    const outfit = outfitById.get(id);
    const item = node("li");
    item.style.setProperty("--theme", themeColors[outfit.member]);
    const link = recordingLink(record.bvid, point);
    const image = node("img");
    image.alt = "";
    image.width = 320;
    image.height = 360;
    image.loading = "lazy";
    setPreview(image, outfit);
    link.append(image, node("small", names[outfit.member]), outfit.name,
      node("small", point ? pointLabel(point) : "打开录播 ↗"));
    item.append(link);
    list.append(item);
  }
  document.title = record.title + " | 录播清单";
  const meta = [record.date.slice(0, 10), entries.length + " 款服装"];
  if (memberUploaders.has(record.up)) meta.unshift(record.up);
  recordings.replaceChildren(back, heading, node("p", meta.join(" · ")), list);
}

function archiveMatches(record, terms, from, to) {
  const date = record.date.slice(0, 10);
  if ((from && date < from) || (to && date > to)) return false;
  if (!terms.length) return true;
  const text = (record.title + " " + record.bvid).toLowerCase();
  return terms.every(term => text.includes(term));
}

const archiveSize = Number(videos.querySelector("#pager").dataset.pageSize);
const archiveCount = Number(recordings.dataset.count);
const archivePages = Math.max(1, Math.ceil(archiveCount / archiveSize));
const archiveCache = new Map();
const details = new Map();

function archivePage(number, pages = archivePages) {
  return Math.min(pages, Math.max(1, Math.floor(Number(number)) || 1));
}

function archiveData(key) {
  if (archiveCache.has(key)) return archiveCache.get(key);
  const path = key === "all" ? "recordings" : "recordings/" + key;
  const request = fetch("media/" + path + ".json" + assetVersion)
    .then(response => {
      if (!response.ok) throw Error("录播加载失败");
      return response.json();
    }).then(data => {
      if (Array.isArray(data)) {
        data.forEach((record, i) => {
          const page = key === "all" ? Math.floor(i / archiveSize) + 1 : key;
          details.set(record.bvid, {record, page});
        });
        if (key === "all") archive = data;
      }
      return data;
    }).catch(error => {
      archiveCache.delete(key);
      throw error;
    });
  archiveCache.set(key, request);
  return request;
}

async function showArchive(route = "") {
  const controller = new AbortController();
  pending = controller;
  const [number, query] = route.split("?");
  if (/^BV[0-9A-Za-z]{10}$/.test(number)) {
    recordings.replaceChildren(node("p", "加载中…"));
    try {
      const {record, page} = details.get(number) || await archiveData(number);
      if (!controller.signal.aborted) showRecording(record, page);
    } catch {
      if (controller.signal.aborted) return;
      const retry = node("button", "加载失败，点击重试");
      retry.onclick = () => showArchive(route);
      recordings.replaceChildren(retry);
    }
    return;
  }
  const params = new URLSearchParams(query);
  const filters = node("form");
  filters.className = "archive-filters";
  filters.setAttribute("role", "search");
  function field(key, label, type) {
    const wrapper = node("label", label);
    const input = node("input");
    input.type = type;
    input.name = key;
    input.value = params.get(key) || "";
    wrapper.append(input);
    filters.append(wrapper);
    return input;
  }
  const search = field("q", "关键词", "search");
  search.placeholder = "录播标题或BV号";
  const from = field("from", "投稿日期从", "date");
  const to = field("to", "至", "date");
  const clear = node("button", "清空筛选");
  clear.type = "button";
  filters.append(clear);
  const summary = node("p");
  summary.setAttribute("aria-live", "polite");
  const list = node("ul");
  list.className = "video-grid";
  const pager = node("div");
  pager.className = "pager";
  pager.setAttribute("role", "navigation");
  pager.setAttribute("aria-label", "录播清单分页");
  let generation = 0;
  async function render(requested, updateUrl) {
    const current = ++generation;
    const stale = () => controller.signal.aborted || current !== generation;
    const filters = new URLSearchParams();
    for (const input of [search, from, to]) {
      if (input.value.trim()) filters.set(input.name, input.value.trim());
    }
    const href = n => "#recordings/" + n + (filters.size ? "?" + filters : "");
    if (updateUrl) history.replaceState({}, "", href(1));
    const terms = search.value.toLowerCase().match(/\S+/g) || [];
    let page = archivePage(requested);
    let pages = archivePages;
    let count = archiveCount;
    let rows = [];
    summary.textContent = "加载中…";
    list.replaceChildren();
    pager.replaceChildren();
    try {
      if (filters.size || archive) {
        const records = archive || await archiveData("all");
        if (stale()) return;
        const matches = records.filter(r => archiveMatches(r, terms, from.value, to.value));
        count = matches.length;
        pages = Math.max(1, Math.ceil(count / archiveSize));
        page = archivePage(requested, pages);
        rows = matches.slice((page - 1) * archiveSize, page * archiveSize);
      } else if (count) {
        rows = await archiveData(page);
        if (stale()) return;
        if (page < pages && !navigator.connection?.saveData) {
          setTimeout(() => {
            if (!stale() && !archive) archiveData(page + 1).catch(() => {});
          }, 800);
        }
      }
    } catch {
      if (stale()) return;
      const retry = node("button", "加载失败，点击重试");
      retry.onclick = () => render(requested, updateUrl);
      summary.replaceChildren(retry);
      return;
    }
    summary.textContent = count
      ? "共 " + format.format(count) + " 场 · 第 " + page + " / " + pages + " 页"
      : from.value && to.value && from.value > to.value
        ? "开始日期不能晚于结束日期" : "没有符合条件的录播，请调整关键词或日期。";
    list.replaceChildren(...rows.map(r => videoCard(r, true)));
    renderPager(pager, page, pages, href);
    main.scrollTop = history.state?.archiveTop || 0;
  }
  filters.oninput = () => render(1, true);
  filters.onsubmit = event => event.preventDefault();
  clear.onclick = () => {
    search.value = from.value = to.value = "";
    render(1, true);
    search.focus();
  };
  recordings.replaceChildren(node("h1", "录播清单（只收录 3D 回）"), filters, summary, list, pager);
  render(number, false);
}

function navigate() {
  const id = location.hash.slice(1);
  const [sectionId, route] = id.split("/");
  const page = sectionId === "recordings" ? recordings
    : id === "dataset" ? dataset : id === "gallery" || Object.hasOwn(names, id) ? gallery : home;
  for (const section of sections) section.hidden = section !== page;
  for (const link of document.querySelectorAll("nav a.home")) {
    if (link.hash === "#" + page.id) {
      link.setAttribute("aria-current", "page");
      document.title = "asoul_vision · " + link.textContent;
    } else link.removeAttribute("aria-current");
  }
  if (page === recordings) {
    main.scrollTop = 0;
    showArchive(route);
    return;
  }
  // 图鉴在清单加载后才有高度，浏览器后退时要等到这里再恢复滚动位置。
  if (page === gallery && history.state?.galleryTop != null) main.scrollTop = history.state.galleryTop;
  else if (Object.hasOwn(names, id)) document.getElementById(id).scrollIntoView();
  else main.scrollTop = 0;
}

async function start() {
  // 直达清单时与图鉴并行加载，渲染时复用同一请求。
  if (!document.body.dataset.outfit && archiveCount && /^#recordings(?:\/|$)/.test(location.hash)) {
    const route = location.hash.split("/")[1] || "";
    const key = /^BV[0-9A-Za-z]{10}$/.test(route) ? route : archivePage(route);
    if (!route.includes("?")) archiveData(key).catch(() => {});
  }
  const response = await fetch("media/catalog.json" + assetVersion);
  if (!response.ok) throw Error("图鉴加载失败");
  const data = await response.json();
  for (const item of data.outfits) outfitById.set(item.id, item);
  const current = data.outfits.find(item => item.id === document.body.dataset.outfit);
  if (current) {
    showVideos(current);
    return;
  }

  data.outfits.sort((a, b) => order.compare(a.name, b.name));
  const people = data.outfits.reduce((sum, item) => sum + item.count, 0);
  const covered = data.outfits.filter(item => item.count > 0);
  const members = new Set(covered.map(item => item.member));
  document.querySelector("#image-total").textContent = format.format(data.images);
  document.querySelector("#coverage").textContent =
    "共 " + format.format(people) + " 个人物标注，覆盖 " + members.size +
    " 位成员的 " + covered.length + " 款服装。";
  if (data.outfits.length) dataset.append(chart(data.outfits));
  for (const member of Object.keys(names)) {
    addCollection(member, data.outfits.filter(item => item.member === member));
  }
  // 切换到衣款路径后，图片、分页数据和导航仍相对站点根目录解析。
  const base = node("base");
  base.href = siteRoot.href;
  document.head.prepend(base);
  history.scrollRestoration = "manual";
  window.addEventListener("popstate", () => {
    const item = data.outfits.find(item => item.id === history.state?.outfit);
    if (item) showVideos(item);
    else {
      pending?.abort();
      navigate();
    }
  });
  navigate();
}

async function loadFonts() {
  try {
    await Promise.all([
      document.fonts.load('400 1em "Guide WenKai"'),
      document.fonts.load('700 1em "Guide WenKai"'),
    ]);
    await document.fonts.ready;
  } catch {
    // 任一字重失败就固定使用系统字体，避免另一份字体稍后替换文字。
    document.documentElement.classList.add("font-fallback");
  }
}

const contentReady = start().catch(() => {
  document.querySelector("#loading-error").hidden = false;
});
Promise.all([contentReady, loadFonts()]).then(() => {
  document.documentElement.classList.remove("loading");
});
