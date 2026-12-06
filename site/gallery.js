const names = {bella:"贝拉",diana:"嘉然",eileen:"乃琳",fiona:"心宜",gladys:"思诺"};
const themeColors = {bella:"#DB7D74",diana:"#E799B0",eileen:"#576690",fiona:"#C93773",gladys:"#7252C0"};
const main = document.querySelector("main");
const outline = document.querySelector("#outline");
const format = new Intl.NumberFormat("zh-CN");
const node = (tag, text) => {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
};

function chart(outfits) {
  const figure = node("figure");
  figure.className = "chart";
  figure.setAttribute("aria-label", "每个成员与服装组合的人物图数，使用左右方向键浏览");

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
    button.onfocus = () => show(button);
    button.onblur = hide;
    button.onclick = () => show(button);
    plot.append(button);
    return button;
  });
  const jumpButtons = new Map();
  function markMember(member) {
    for (const [id, button] of jumpButtons) {
      if (id === member) button.setAttribute("aria-current", "true");
      else button.removeAttribute("aria-current");
    }
  }
  for (const [member, start] of groups) {
    const button = node("button", names[member]);
    button.type = "button";
    button.style.setProperty("--theme", themeColors[member]);
    button.onclick = () => {
      hide();
      viewport.scrollLeft = start.offsetLeft;
    };
    jumpButtons.set(member, button);
    memberNav.append(button);
  }
  markMember(memberOrder[0]);
  plot.addEventListener("pointerleave", () => {
    if (buttons.includes(document.activeElement)) show(document.activeElement);
    else hide();
  });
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
  viewport.addEventListener("scroll", () => {
    const first = [...groups].findLast(([, bar]) => bar.offsetLeft <= viewport.scrollLeft + 1);
    if (first) markMember(first[0]);
    if (active) {
      const visible = viewport.getBoundingClientRect();
      const bar = active.getBoundingClientRect();
      if (bar.right <= visible.left || bar.left >= visible.right) hide();
      else show(active);
    }
  });
  return figure;
}

function datasetOverview(data) {
  const intro = node("section");
  intro.className = "intro";
  const heading = node("h1");
  heading.append("共 ", node("strong", format.format(data.images)), " 张图");
  const process = node("p", "YOLOv8n定位人物，SAM2.1抠出人物。人工修正定位框和蒙版、标注成员和衣名。");
  intro.append(heading, node("p", "基本覆盖 2026 年 12 月 6 日之前的服装。"), process, chart(data.outfits));
  main.replaceChildren(intro);
}

function photos(item, tiles) {
  const grid=node("div"); grid.className="photos"; grid.setAttribute("aria-label",names[item.member]+" · "+item.name);
  for(let i=0;i<item.count;i++){
    const plate=Math.floor(i/tiles.capacity), local=i%tiles.capacity, col=local%tiles.columns, row=Math.floor(local/tiles.columns);
    const rows=Math.ceil(Math.min(tiles.capacity,item.count-plate*tiles.capacity)/tiles.columns);
    const photo=node("div"); photo.className="photo"; photo.setAttribute("role","img");
    photo.setAttribute("aria-label",names[item.member]+" · "+item.name+"，第 "+(i+1)+" 张");
    photo.style.backgroundImage="url(plates/"+item.id+"-"+plate+".webp)";
    photo.style.backgroundSize=(tiles.columns*100)+"% "+(rows*100)+"%";
    photo.style.backgroundPosition=(100*col/(tiles.columns-1))+"% "+(rows===1?0:100*row/(rows-1))+"%";
    const source=item.image_sources?.[i];
    if(source){
      const card=node("figure"); card.className="photo-card";
      const caption=node("figcaption",source);
      caption.title=source;
      card.append(photo,caption);
      grid.append(card);
    } else grid.append(photo);
  }
  main.replaceChildren(grid);
}

function outlineEntry(tag, label, count) {
  const entry = node(tag);
  const name = node("span", label);
  const number = node("span", format.format(count));
  name.className = "outline-name";
  number.className = "outline-count";
  entry.append(name, number);
  return entry;
}

async function start(){
  const response=await fetch("media/catalog.json");
  if(!response.ok)throw Error("目录加载失败，请刷新重试。");
  const data=await response.json(),byId=new Map(data.outfits.map(o=>[o.id,o])),links=new Map();
  links.set("home",document.querySelector('a[href="#home"]'));
  links.set("dataset",document.querySelector('a[href="#dataset"]'));
  for(const [member,name] of Object.entries(names)){
    const outfits = data.outfits.filter(item => item.member === member)
      .sort((a, b) => a.name.localeCompare(b.name, "zh-CN"));
    const total = outfits.reduce((sum, item) => sum + item.count, 0);
    const details = node("details");
    const list = node("div");
    list.className = "outfits";
    details.append(outlineEntry("summary", name, total), list);
    for (const item of outfits) {
      const link = outlineEntry("a", item.name, item.count);
      link.href = "#" + item.id;
      list.append(link);
      links.set(item.id, link);
    }
    outline.append(details);
  }
  function render(){
    const id = location.hash.slice(1);
    const item = byId.get(id);
    const key = links.has(id) ? id : "home";
    for(const a of links.values())a.removeAttribute("aria-current");
    links.get(key).setAttribute("aria-current","page");
    main.classList.toggle("gallery-view",Boolean(item));
    if(item){
      links.get(id).closest("details").open=true;
      photos(item,data.tiles);
    }else if(key==="dataset"){
      datasetOverview(data);
    }else{
      main.replaceChildren(document.querySelector("#project-intro").content.cloneNode(true));
    }
    main.scrollTop=0;
  }
  window.addEventListener("hashchange",render);render();
}
start().catch(e=>{const p=node("p",e.message);p.className="loading-error";main.replaceChildren(p)});
