import {connect,getVideo,saveTrack} from '../../bili-download/scripts/bili.mjs'
import {readFile,rename,rm} from 'node:fs/promises'
import {setTimeout as sleep} from 'node:timers/promises'

// 官方空间里的直播回放系列，普通投稿流不包含全部回放。
const series = [
  [672328094,222940,'嘉然今天吃什么'],
  [672353429,222938,'贝拉kira'],
  [672342685,222754,'乃琳Queen'],
  [3537115310721781,3692011,'思诺snow'],
  [3537115310721181,3698069,'心宜不是心仪']
]
async function scan(client, limit) {
  const site=JSON.parse(await readFile(new URL('../../../../site/recordings.json',import.meta.url),'utf8'))
  const known=new Set(site.map(x=>x.bvid))
  const rows=new Map(),anchors=[]
  for (const [mid,series_id,up] of series) {
    const seen=new Set()
    let anchor=null
    for (let pn=1; pn<=limit; pn++) {
      const query=new URLSearchParams({mid,series_id,pn,ps:30,sort:'desc'})
      const {archives,page}=await client.video.request.get('https://api.bilibili.com/x/series/archives?'+query)
      if(!archives?.length || page.num!==pn) throw Error('列表异常 '+up+' '+pn)
      for (const {bvid,title,pubdate,duration,upMid} of archives) {
        if(Number(upMid)!==mid || !/^BV[A-Za-z0-9]{10}$/.test(bvid)) throw Error('投稿归属异常 '+bvid)
        if(known.has(bvid)){anchor=bvid; break}
        rows.set(bvid,{bvid,title,up,pubtime:pubdate,duration})
        seen.add(bvid)
      }
      if(anchor || pn*page.size>=page.total) break
      await sleep(450)
    }
    if(!anchor) throw Error(up+' 未找到已收录边界，停止扫描')
    anchors.push({up,anchor,count:seen.size})
    console.error(up,anchor,'新增',seen.size)
  }
  return {anchors,jobs:[...rows.values()].sort((a,b)=>b.pubtime-a.pubtime)}
}

async function request([action,bvid,cid]){
  const signal=AbortSignal.timeout(7200000)
  const {client,uid}=await connect(signal)
  if(action==='scan') return scan(client,Number(bvid))
  if(action==='index'){
    const {mid,series_id,keyword,pn}=JSON.parse(bvid)
    const ps=30
    if(series_id){
      const query=new URLSearchParams({mid,series_id,pn,ps,sort:'desc'})
      const {archives,page}=await client.video.request.get('https://api.bilibili.com/x/series/archives?'+query)
      return {page:{pn:page.num,ps:page.size,count:page.total},list:{vlist:archives.map(
        ({bvid,title,pubdate,upMid})=>({bvid,title,created:pubdate,mid:upMid}))}}
    }
    const {page,list}=await client.user.getVideos({mid,keyword,pn:String(pn),ps:String(ps)},true)
    return {page,list:{vlist:list.vlist.map(({bvid,title,created,mid})=>({bvid,title,created,mid}))}}
  }
  if(action==='parts') return (await getVideo(client,bvid)).parts
  if(action!=='video'||!/^BV\w{10}$/.test(bvid)||!/^\d+$/.test(cid)) throw Error('参数错误')
  if(!uid) throw Error('请先通过 bili-download 登录')
  const {dash}=await client.video.playurl({bvid,cid:Number(cid),qn:64,fnval:16|4048})
  const video=dash?.video?.filter(v=>v.height>0 && v.height<=720 && (v.baseUrl||v.base_url))
    .sort((a,b)=>b.height-a.height||a.bandwidth-b.bandwidth)[0]
  if(!video) throw Error('没有可用的720P或更低画质视频流')
  const name=bvid+'-'+cid+'.m4s'
  try {
    await saveTrack(video,name+'.part',bvid,signal)
    await rename(name+'.part',name)
  } finally {await rm(name+'.part',{force:true})}
  return video.height
}

async function main() {
  if (process.argv[2] !== 'worker') {
    console.log(JSON.stringify(await request(process.argv.slice(2))))
    return
  }
  const {createInterface} = await import('node:readline')
  for await (const line of createInterface({input:process.stdin})) {
    try {
      const data = await request(JSON.parse(line))
      console.log(JSON.stringify({data}))
    } catch (error) {
      console.log(JSON.stringify({error:error.message}))
    }
  }
}
main().catch(error=>{console.error(error.message);process.exitCode=1})
