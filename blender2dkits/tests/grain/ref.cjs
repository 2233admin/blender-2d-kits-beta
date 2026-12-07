// usage: node ref.cjs <sharpModule> <job.json>; job = [{svg, out}]; writes raw RGBA (straight) files
const fs=require('fs'); const sharp=require(process.argv[2]);
const jobs=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
(async()=>{ for(const j of jobs){
  const {data,info}=await sharp(Buffer.from(j.svg)).ensureAlpha().raw().toBuffer({resolveWithObject:true});
  fs.writeFileSync(j.out,data); }})().catch(e=>{console.error(e);process.exit(1)});
