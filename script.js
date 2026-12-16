// Mubara Saleem — Interactive Machine Learning Algorithm Lab
const toggle = document.getElementById("menuToggle");
const nav = document.getElementById("nav");
if (toggle && nav) {
  toggle.addEventListener("click", () => nav.classList.toggle("open"));
  nav.querySelectorAll("a").forEach(link => link.addEventListener("click", () => nav.classList.remove("open")));
}
const yearNode = document.getElementById("year");
if (yearNode) yearNode.textContent = new Date().getFullYear();

(() => {
  const $ = id => document.getElementById(id);
  const lab = $("mlChart");
  if (!lab || typeof Chart === "undefined") return;
  const descriptions = {
    linear:["Linear Regression","Fit a straight line that best describes the relationship between two numeric variables.","It estimates a slope and intercept by minimizing the sum of squared differences between actual and predicted values.","Generate another trend dataset and watch how outliers can pull the fitted line."],
    logistic:["Logistic Regression","Estimate the probability that a data point belongs to one of two classes.","A weighted sum of the features is passed through a sigmoid function to produce a probability between zero and one.","Change the learning rate and observe how the probability-based boundary separates the two groups."],
    knn:["K-Nearest Neighbors","Classify a point by looking at the labels of its closest training examples.","KNN measures distances to nearby points and uses a majority vote among the K nearest neighbors.","Try small and large K values. A small K is sensitive to individual points; a larger K smooths the decision."],
    kmeans:["K-Means Clustering","Discover groups in unlabeled data by repeatedly assigning points to their nearest centroid.","K-Means alternates between assigning each point to a cluster and moving each centroid to the mean of its assigned points.","Change the number of clusters and regenerate the data to explore different groupings."],
    tree:["Decision Tree","Classify observations by following a sequence of feature-based questions.","The tree searches for splits that reduce Gini impurity, then predicts using the majority class in a leaf.","Limit the tree depth to see the trade-off between a simple model and a more detailed set of rules."],
    forest:["Random Forest","Combine several decision trees and let them vote on the final class.","Each tree learns from a bootstrap sample. The forest aggregates their predictions using majority voting.","Increase the number of trees to see how an ensemble combines many different decision rules."],
    svm:["Support Vector Machine","Find a separating boundary with the widest possible margin between two classes.","A linear SVM learns a boundary while penalizing points that fall on the wrong side of the margin.","Adjust regularization to explore the balance between a wider margin and classification errors."],
    bayes:["Naive Bayes","Predict a class using probability estimates based on the observed feature values.","Gaussian Naive Bayes estimates each feature's mean and variance within each class, then applies Bayes' theorem.","Inspect class probabilities and compare the model on groups with different feature distributions."]
  };
  let points = [], chart = null, current = "linear", lastRun = false, customData = false;
  const defaults = {k:5,clusters:3,depth:4,trees: nine(),rate:.08,regularization:1};
  function nine(){return 9;}
  let params = {...defaults};
  const randn = () => {let u=0,v=0;while(!u)u=Math.random();while(!v)v=Math.random();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);};
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
  function makeData(type="blobs",n=100){
    const out=[];
    for(let i=0;i<n;i++){
      let label=i%2; const t=Math.random()*Math.PI;
      let x,y;
      if(type==="linear"){x=randn()*2.3;y=1.25*x+randn()*1.05+1.2;}
      else if(type==="moons"){const a=Math.random()*Math.PI;if(label===0){x=Math.cos(a);y=Math.sin(a);}else{x=1-Math.cos(a);y=.48-Math.sin(a);}x+=randn()*.12;y+=randn()*.12;}
      else {const angle=label?Math.PI*.8:0,cx=label?1.7:-1.7,cy=label?1.3:-1.3;x=cx+randn()*.85*Math.cos(angle)-randn()*.15;y=cy+randn()*.65;}
      if(type==="linear") label=y>1.2?1:0; out.push({x,y,label});
    }
    return out;
  }
  function csvParse(text){
    const rows=text.trim().split(/\r?\n/).map(r=>r.split(/,(?=(?:[^"]*"[^"]*")*[^"]*$)/).map(v=>v.trim().replace(/^"|"$/g,"")));
    if(rows.length<4)throw Error("Please provide at least three data rows and a header.");
    let start=rows[0].some(v=>Number.isNaN(Number(v)))?1:0;
    const numeric=[];
    for(let c=0;c<rows[0].length;c++){const vals=rows.slice(start).map(r=>Number(r[c]));if(vals.every(Number.isFinite))numeric.push(c);}
    if(numeric.length<2)throw Error("CSV needs at least two numeric columns.");
    const labelCol=rows[0].length>numeric[2]&&numeric.length>=3?numeric[2]:-1;
    const raw=rows.slice(start).map(r=>({x:Number(r[numeric[0]]),y:Number(r[numeric[1]]),raw:labelCol>=0?r[labelCol]:null})).filter(p=>Number.isFinite(p.x)&&Number.isFinite(p.y));
    if(raw.length<4)throw Error("Not enough valid numeric rows.");
    if(labelCol>=0){const vals=[...new Set(raw.map(p=>p.raw))];if(vals.length===2)raw.forEach(p=>p.label=vals.indexOf(p.raw));else raw.forEach(p=>p.label=p.raw);}
    else raw.forEach(p=>p.label=p.y>=median(raw.map(q=>q.y))?1:0);
    return raw.map(p=>({x:p.x,y:p.y,label:p.label}));
  }
  function median(a){const s=[...a].sort((x,y)=>x-y);return s[Math.floor(s.length/2)];}
  function mean(a){return a.reduce((s,v)=>s+v,0)/Math.max(1,a.length);}
  function sigmoid(z){return 1/(1+Math.exp(-clamp(z,-30,30)));}
  function splitData(data){const shuffled=[...data].sort(()=>Math.random()-.5),n=Math.max(2,Math.floor(shuffled.length*.75));return [shuffled.slice(0,n),shuffled.slice(n)];}
  function accuracy(actual,pred){return actual.filter((v,i)=>String(v)===String(pred[i])).length/Math.max(1,actual.length);}
  function trainLogistic(train,rate=params.rate){let w=[0,0],b=0;for(let epoch=0;epoch<650;epoch++){let gw=0,gv=0,gb=0;train.forEach(p=>{const e=sigmoid(w[0]*p.x+w[1]*p.y+b)-Number(p.label);gw+=e*p.x;gv+=e*p.y;gb+=e;});w[0]-=rate*gw/train.length;w[1]-=rate*gv/train.length;b-=rate*gb/train.length;}return {w,b,predict:p=>sigmoid(w[0]*p.x+w[1]*p.y+b)>=.5?1:0,prob:p=>sigmoid(w[0]*p.x+w[1]*p.y+b)};}
  function knnPredict(train,p,k){const near=train.map(q=>({d:(q.x-p.x)**2+(q.y-p.y)**2,label:q.label,point:q})).sort((a,b)=>a.d-b.d).slice(0,Math.min(k,train.length));const counts=new Map();near.forEach(q=>counts.set(q.label,(counts.get(q.label)||0)+1));return {label:[...counts].sort((a,b)=>b[1]-a[1])[0][0],near};}
  function gini(group){if(!group.length)return 0;const counts={};group.forEach(p=>counts[p.label]=(counts[p.label]||0)+1);return 1-Object.values(counts).reduce((s,n)=>s+(n/group.length)**2,0);}
  function buildTree(data,depth=0,maxDepth=params.depth){const labels=[...new Set(data.map(p=>p.label))],majority=labels.sort((a,b)=>data.filter(p=>p.label===b).length-data.filter(p=>p.label===a).length)[0];if(depth>=maxDepth||labels.length<2||data.length<5)return {leaf:true,value:majority};let best=null,parent=gini(data);for(const feature of ["x","y"]){const vals=[...new Set(data.map(p=>p[feature]))].sort((a,b)=>a-b);for(let i=1;i<vals.length;i++){const t=(vals[i-1]+vals[i])/2,left=data.filter(p=>p[feature]<=t),right=data.filter(p=>p[feature]>t);if(!left.length||!right.length)continue;const gain=parent-(left.length/data.length)*gini(left)-(right.length/data.length)*gini(right);if(!best||gain>best.gain)best={feature,t,left,right,gain};}}if(!best||best.gain<.001)return {leaf:true,value:majority};return {leaf:false,feature:best.feature,t:best.t,left:buildTree(best.left,depth+1,maxDepth),right:buildTree(best.right,depth+1,maxDepth)};}
  function treePredict(node,p){while(!node.leaf)node=p[node.feature]<=node.t?node.left:node.right;return node.value;}
  function treeText(node,depth=0){if(node.leaf)return `${"  ".repeat(depth)}Leaf → ${node.value}`;return `${"  ".repeat(depth)}${node.feature} ≤ ${node.t.toFixed(2)}\n${treeText(node.left,depth+1)}\n${treeText(node.right,depth+1)}`;}
  function trainForest(train){const trees=[];for(let t=0;t<params.trees;t++){const sample=Array.from({length:train.length},()=>train[Math.floor(Math.random()*train.length)]);trees.push(buildTree(sample,0,params.depth));}return {trees,predict:p=>{const votes={};trees.forEach(tree=>{const c=treePredict(tree,p);votes[c]=(votes[c]||0)+1;});return Object.entries(votes).sort((a,b)=>b[1]-a[1])[0][0];}};}
  function trainSvm(train){let w=[0,0],b=0;const lambda=1/Math.max(.05,params.regularization),rate=.025;for(let epoch=0;epoch<900;epoch++){train.forEach(p=>{const y=Number(p.label)===1?1:-1,margin=y*(w[0]*p.x+w[1]*p.y+b);w[0]*=(1-rate*lambda);w[1]*=(1-rate*lambda);if(margin<1){w[0]+=rate*y*p.x;w[1]+=rate*y*p.y;b+=rate*y;}});}return {w,b,predict:p=>(w[0]*p.x+w[1]*p.y+b)>=0?1:0};}
  function trainBayes(train){const classes=[...new Set(train.map(p=>p.label))],stats={};classes.forEach(c=>{const group=train.filter(p=>String(p.label)===String(c));stats[c]={prior:group.length/train.length,features:["x","y"].map(f=>{const m=mean(group.map(p=>p[f]));return {m,v:Math.max(.0001,mean(group.map(p=>(p[f]-m)**2)))}})};});const probability=(p,c)=>{const s=stats[c];let log=Math.log(s.prior);[p.x,p.y].forEach((v,i)=>{const z=s.features[i];log+=-.5*Math.log(2*Math.PI*z.v)-((v-z.m)**2)/(2*z.v);});return log;};return {stats,probabilities:p=>{const logs=classes.map(c=>[c,probability(p,c)]),max=Math.max(...logs.map(v=>v[1])),ex=logs.map(v=>[v[0],Math.exp(v[1]-max)]),sum=ex.reduce((s,v)=>s+v[1],0);return ex.map(v=>[v[0],v[1]/sum]);},predict:p=>{const pr=classes.map(c=>[c,probability(p,c)]).sort((a,b)=>b[1]-a[1]);return pr[0][0];}};}
  function linearFit(data){const mx=mean(data.map(p=>p.x)),my=mean(data.map(p=>p.y)),sxx=data.reduce((s,p)=>s+(p.x-mx)**2,0),sxy=data.reduce((s,p)=>s+(p.x-mx)*(p.y-my),0),slope=sxy/(sxx||1),intercept=my-slope*mx;const pred=data.map(p=>slope*p.x+intercept),ssr=data.reduce((s,p,i)=>s+(p.y-pred[i])**2,0),sst=data.reduce((s,p)=>s+(p.y-my)**2,0);return {slope,intercept,r2:1-ssr/(sst||1)};}
  function renderChart(sets,opts={}){if(chart)chart.destroy();chart=new Chart(lab,{type:"scatter",data:{datasets:sets},options:{responsive:true,maintainAspectRatio:false,animation:{duration:opts.animate===false?0:450},plugins:{legend:{display:false},tooltip:{backgroundColor:"#14243a",titleColor:"#fff",bodyColor:"#d3e5f7"}},scales:{x:{title:{display:true,text:"Feature 1",color:"#8ea5c6"},ticks:{color:"#7e92af"},grid:{color:"#26364d"}},y:{title:{display:true,text:"Feature 2",color:"#8ea5c6"},ticks:{color:"#7e92af"},grid:{color:"#26364d"}}}}});}
  const classColors=["#55c9c0","#a69cff","#f3b66b","#e57d9a","#79a9ee","#b8d67c"];
  function classSets(data,predicted=null,extra=[]){const labels=[...new Set(data.map(p=>p.label))];const sets=labels.map((label,i)=>({label:`Class ${label}`,data:data.filter(p=>String(p.label)===String(label)).map(p=>({x:p.x,y:p.y})),backgroundColor:classColors[i%classColors.length],pointRadius:4,pointHoverRadius:6}));return sets.concat(extra);}
  function lineSet(m,b,xmin,xmax,color="#a69cff",dash=[]){return {type:"line",label:"Model boundary",data:[{x:xmin,y:m*xmin+b},{x:xmax,y:m*xmax+b}],borderColor:color,borderWidth:2,borderDash:dash,pointRadius:0};}
  function showMetrics(status,score,detail){$("metricStatus").textContent=status;$("metricScore").textContent=score;$("metricSamples").textContent=points.length;$("metricDetail").textContent=detail;}
  function setParams(){const specs={linear:[],logistic:[['rate','Learning rate',.01,.3,.01]],knn:[['k','Neighbors (K)',1,25,1]],kmeans:[['clusters','Clusters (K)',2,6,1]],tree:[['depth','Maximum depth',1,8,1]],forest:[['trees','Number of trees',3,25,2],['depth','Tree depth',1,7,1]],svm:[['regularization','Regularization (C)',.1,5,.1]],bayes:[]};$("parameterControls").innerHTML=(specs[current]||[]).map(([key,label,min,max,step])=>`<div class="ml-parameter"><label for="param-${key}">${label}<output id="out-${key}">${params[key]}</output></label><input id="param-${key}" type="range" min="${min}" max="${max}" step="${step}" value="${params[key]}"></div>`).join("");(specs[current]||[]).forEach(([key])=>{$(`param-${key}`).addEventListener("input",e=>{params[key]=Number(e.target.value);$(`out-${key}`).textContent=params[key];lastRun=false;$("metricStatus").textContent="Parameters changed";});});}
  function selectAlgorithm(key){current=key;document.querySelectorAll(".algorithm-choice").forEach(b=>b.classList.toggle("active",b.dataset.algorithm===key));const d=descriptions[key];$("algorithmTitle").textContent=d[0];$("algorithmDescription").textContent=d[1];$("algorithmExplanation").textContent=d[2];$("algorithmTip").textContent=d[3];$("chartHeading").textContent=key==="linear"?"Data and best-fit line":key==="kmeans"?"Cluster assignments and centroids":"Feature space and model output";$("chartHint").textContent="Select Run algorithm to train and visualize this model.";setParams();lastRun=false;showMetrics("Not run","—","—");renderChart(classSets(points));}
  function run(){if(points.length<4)return;const [train,test]=splitData(points);const xmin=Math.min(...points.map(p=>p.x)),xmax=Math.max(...points.map(p=>p.x));let sets=[],score="—",detail="—",hint="Model trained successfully.";
    if(current==="linear") {const f=linearFit(points);sets=[{label:"Observations",data:points.map(p=>({x:p.x,y:p.y})),backgroundColor:"#55c9c0",pointRadius:4}, {type:"line",label:"Best fit",data:[{x:xmin,y:f.slope*xmin+f.intercept},{x:xmax,y:f.slope*xmax+f.intercept}],borderColor:"#a69cff",borderWidth:3,pointRadius:0}];score=f.r2.toFixed(3);detail=`slope ${f.slope.toFixed(2)}`;hint=`y = ${f.slope.toFixed(3)}x + ${f.intercept.toFixed(3)} · R² = ${f.r2.toFixed(3)}`;}
    else if(current==="kmeans"){const k=params.clusters,centroids=Array.from({length:k},(_,i)=>({...points[Math.floor(i*points.length/k)]}));let groups=points.map(()=>0);for(let iter=0;iter<18;iter++){groups=points.map(p=>{let best=0,dist=Infinity;centroids.forEach((c,i)=>{const d=(p.x-c.x)**2+(p.y-c.y)**2;if(d<dist){dist=d;best=i;}});return best;});centroids.forEach((c,i)=>{const g=points.filter((p,j)=>groups[j]===i);if(g.length){c.x=mean(g.map(p=>p.x));c.y=mean(g.map(p=>p.y));}});}sets=Array.from({length:k},(_,i)=>({label:`Cluster ${i+1}`,data:points.filter((p,j)=>groups[j]===i).map(p=>({x:p.x,y:p.y})),backgroundColor:classColors[i],pointRadius:4}));sets.push({label:"Centroids",data:centroids.map(c=>({x:c.x,y:c.y})),backgroundColor:"#fff",borderColor:"#fff",pointStyle:"crossRot",pointRadius:10,pointBorderWidth:3});const inertia=points.reduce((s,p,i)=>s+(p.x-centroids[groups[i]].x)**2+(p.y-centroids[groups[i]].y)**2,0);score=inertia.toFixed(1);detail=`${k} centroids`;hint=`K-Means converged after 18 assignment/update rounds · within-cluster sum of squares ${inertia.toFixed(1)}`;}
    else {let model,predict,extra=[];if(current==="logistic"){model=trainLogistic(train);predict=model.predict;const m=-model.w[0]/(model.w[1]||.0001),b=-model.b/(model.w[1]||.0001);extra.push(lineSet(m,b,xmin,xmax));detail=`P(class 1) = ${model.prob({x:mean(points.map(p=>p.x)),y:mean(points.map(p=>p.y))}).toFixed(2)} at data center`;hint="Sigmoid probabilities are converted to classes at the 0.50 threshold.";}
      if(current==="knn"){predict=p=>knnPredict(train,p,params.k).label;const sample=points[Math.floor(points.length/2)],near=knnPredict(train,sample,params.k).near;extra.push({label:"Query point",data:[{x:sample.x,y:sample.y}],backgroundColor:"#fff",pointRadius:8,pointStyle:"rectRot"},{label:"Nearest neighbors",data:near.map(q=>({x:q.point.x,y:q.point.y})),backgroundColor:"#f3b66b",pointRadius:7,pointStyle:"triangle"});detail=`K = ${params.k}`;hint=`Highlighted: ${params.k} nearest neighbors of one sample point.`;}
      if(current==="tree"){model=buildTree(train);predict=p=>treePredict(model,p);detail=`depth limit ${params.depth}`;hint=treeText(model).replaceAll("\n"," · ").slice(0,260);$("algorithmExplanation").textContent="Learned tree structure: "+treeText(model).replaceAll("\n"," | ");}
      if(current==="forest"){model=trainForest(train);predict=model.predict;detail=`${params.trees} trees · depth ${params.depth}`;hint=`Each of ${params.trees} bootstrapped trees casts one vote; the majority wins.`;}
      if(current==="svm"){model=trainSvm(train);predict=model.predict;const m=-model.w[0]/(model.w[1]||.0001),b=-model.b/(model.w[1]||.0001),margin=1/Math.sqrt(model.w[0]**2+model.w[1]**2||1);extra.push(lineSet(m,b,xmin,xmax),lineSet(m,b+margin*Math.sqrt(1+m*m),xmin,xmax,"#f3b66b",[5,4]),lineSet(m,b-margin*Math.sqrt(1+m*m),xmin,xmax,"#f3b66b",[5,4]));detail=`C = ${params.regularization}`;hint="Solid line: decision boundary · dashed lines: approximate margins.";}
      if(current==="bayes"){model=trainBayes(train);predict=model.predict;const probs=model.probabilities(points[0]);detail=probs.map(v=>`${v[0]}: ${(v[1]*100).toFixed(0)}%`).join(" / ");hint=`Example probabilities for first point: ${detail}`;}
      const predTest=test.map(p=>predict(p)),acc=accuracy(test.map(p=>p.label),predTest);score=`${(acc*100).toFixed(1)}%`;sets=classSets(points,null,extra);
    }
    renderChart(sets);showMetrics("Trained",score,detail);$("chartHint").textContent=hint;$("sampleCount").textContent=`${points.length} samples · ${current==="linear"?"regression":"classification / clustering"}`;lastRun=true;
  }
  function reset(){params={...defaults};setParams();lastRun=false;showMetrics("Not run","—","—");$("chartHint").textContent="Parameters reset. Select Run algorithm to train.";$("chartHeading").textContent=descriptions[current][0]+" visualization";renderChart(classSets(points));}
  document.querySelectorAll(".algorithm-choice").forEach(b=>b.addEventListener("click",()=>selectAlgorithm(b.dataset.algorithm)));
  $("runBtn").addEventListener("click",run);$("resetBtn").addEventListener("click",reset);
  $("datasetSelect").addEventListener("change",e=>{if(e.target.value==="linear"){points=makeData("linear");selectAlgorithm("linear");}else{points=makeData(e.target.value);selectAlgorithm("logistic");}$("sampleCount").textContent=`${points.length} samples`;});
  $("regenerateBtn").addEventListener("click",()=>{points=makeData($("datasetSelect").value);customData=false;$("uploadStatus").textContent="New random sample dataset generated.";selectAlgorithm(current);$("sampleCount").textContent=`${points.length} samples`;});
  $("csvUpload").addEventListener("change",async e=>{const file=e.target.files[0];if(!file)return;try{points=csvParse(await file.text());customData=true;$("uploadStatus").textContent=`Loaded ${file.name} · ${points.length} valid rows`;selectAlgorithm(current);$("sampleCount").textContent=`${points.length} samples`;$("chartHint").textContent="CSV loaded. Choose an algorithm and run it.";}catch(err){$("uploadStatus").textContent=err.message;}e.target.value="";});
  $("compareBtn").addEventListener("click",()=>{const [train,test]=splitData(points);const comparisonTree=buildTree(train,0,4);const methods=[ ["Logistic",trainLogistic(train).predict], ["KNN",p=>knnPredict(train,p,5).label], ["Decision tree",p=>treePredict(comparisonTree,p)], ["Naive Bayes",trainBayes(train).predict], ["SVM",trainSvm(train).predict] ];const results=methods.map(([name,predict])=>({name,score:accuracy(test.map(p=>p.label),test.map(predict))})).sort((a,b)=>b.score-a.score);$("compareResults").innerHTML=results.map(r=>`<div class="compare-result">${r.name}<b>${(r.score*100).toFixed(1)}%</b></div>`).join("");});
  points=makeData("linear");$("datasetSelect").value="linear";$("sampleCount").textContent=`${points.length} samples`;selectAlgorithm("linear");
})();
