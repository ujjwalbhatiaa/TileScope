// Smoke-test the self-contained report logic without a browser or npm packages.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync('index.html','utf8');
const elements = Object.fromEntries([...html.matchAll(/id="(\w+)"/g)].map(m=>[m[1],{}]));
const selects = ['mask','n','plan'].map(id=>elements[id]);
const document = {
    getElementById: id=>elements[id],
    querySelectorAll: selector=>selector==='select'?selects:[]
};
const [mask,n,plan] = selects;
mask.value='causal';
n.value='4096';
plan.value='64 × 1';
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document});
for (const mode of ['full','causal','local128']) {
    mask.value=mode;
    for (const length of [256,512,1024,2048,4096]) {
        n.value=String(length);
        for (const config of ['16 × 1','64 × 1','64 × 4','256 × 1']) {
            plan.value=config;
            plan.onchange();
            const [tile,workers]=config.split(' × ').map(Number);
            const size=4*tile*workers;
            assert.equal(elements.bytes.textContent,size===1024?'1 KiB':size+' B');
            assert.equal(elements.step.max, Math.ceil((mode==='local128'?128:length)/tile));
            assert.ok(parseFloat(elements.time.textContent)>0);
            assert.ok(+elements.err.textContent<=2e-5);
            assert.equal(elements.plot.innerHTML.match(/<circle/g).length,10);
            assert.equal(elements.bars.innerHTML.match(/class="track"/g).length,5);
            elements.step.value=elements.step.max;
            elements.step.oninput();
            assert.ok(elements.read.textContent.includes('–'+(length-1)+' ·'));
            elements.again.onclick();
            assert.equal(elements.step.value,1);
        }
    }
}
console.log('Report logic verified for 60 combinations and tile resets.');
