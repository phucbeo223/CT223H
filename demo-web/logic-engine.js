'use strict';
// A finite-domain interpreter for the exact AST exported from submission.py.
// No eval, server, package installation or network requests are needed.
window.LogicEngine = (() => {
  const atom = (name, ...args) => ({op:'Atom',name,args});
  const binary = (op,left,right) => ({op,left,right});
  const and = (a,b) => binary('And',a,b);
  const implies = (a,b) => binary('Implies',a,b);
  const forall = (variable,body) => ({op:'Forall',variable,body});
  const exists = (variable,body) => ({op:'Exists',variable,body});
  const key = (name,args=[]) => name+(args.length?`(${args.join(',')})`:'');

  function evaluate(form, facts, domain=[], bindings={}) {
    switch(form.op) {
      case 'Boolean': return form.value;
      case 'Atom': {
        const args=form.args.map(arg=>{
          if(!arg.startsWith('$'))return arg;
          if(!(arg in bindings))throw new Error(`Unbound variable ${arg}`);
          return bindings[arg];
        });
        return form.name==='Equals'?args[0]===args[1]:facts.has(key(form.name,args));
      }
      case 'Not': return !evaluate(form.arg,facts,domain,bindings);
      case 'And': return evaluate(form.left,facts,domain,bindings)&&evaluate(form.right,facts,domain,bindings);
      case 'Or': return evaluate(form.left,facts,domain,bindings)||evaluate(form.right,facts,domain,bindings);
      case 'Implies': return !evaluate(form.left,facts,domain,bindings)||evaluate(form.right,facts,domain,bindings);
      case 'Forall': return domain.every(value=>evaluate(form.body,facts,domain,{...bindings,[form.variable]:value}));
      case 'Exists': return domain.some(value=>evaluate(form.body,facts,domain,{...bindings,[form.variable]:value}));
      default: throw new Error(`Unsupported operator: ${form.op}`);
    }
  }
  function format(form) {
    switch(form.op){
      case 'Boolean':return form.value?'⊤':'⊥';
      case 'Atom':return form.name==='Equals'?`${form.args[0]} = ${form.args[1]}`:key(form.name,form.args).replaceAll('$','');
      case 'Not':return `¬${format(form.arg)}`;
      case 'And':case 'Or':case 'Implies':return `(${format(form.left)} ${ {And:'∧',Or:'∨',Implies:'→'}[form.op]} ${format(form.right)})`;
      case 'Forall':case 'Exists':return `${form.op==='Forall'?'∀':'∃'}${form.variable.slice(1)} ${format(form.body)}`;
      default:throw new Error('Unknown operator');
    }
  }
  function truthTable(form,names){
    return Array.from({length:2**names.length},(_,mask)=>{
      const values=names.map((_,i)=>Boolean(mask&(1<<(names.length-i-1))));
      return {values,result:evaluate(form,new Set(names.filter((_,i)=>values[i])))};
    });
  }
  function liarModels(data,truthCount=1,culpritCount=1,enabled=[true,true,true,true]) {
    const people=data.people,models=[];
    for(let mask=0;mask<256;mask++){
      const truths=people.filter((_,i)=>mask&(1<<i)),culprits=people.filter((_,i)=>mask&(1<<(i+4)));
      if(truthCount!=='any'&&truths.length!==Number(truthCount))continue;
      if(culpritCount!=='any'&&culprits.length!==Number(culpritCount))continue;
      const facts=new Set([...truths.map(p=>key('TellTruth',[p])),...culprits.map(p=>key('CrashedServer',[p]))]);
      if(data.formulas.slice(0,4).every((form,i)=>!enabled[i]||evaluate(form,facts,people)))models.push({truths,culprits,facts:[...facts].sort()});
    }
    return models;
  }
  function classify(models,person) {
    if(!models.length)return 'INCONSISTENT';
    const count=models.filter(m=>m.culprits.includes(person)).length;
    return count===models.length?'ENTAILMENT':count===0?'CONTRADICTION':'CONTINGENT';
  }

  const nouns=['cat','tabby','mammal','person'],verbs=['likes','feeds'],names=['garfield','pluto','jon'];
  function parse(sentence) {
    const text=sentence.trim().toLowerCase();
    if(text.length>240)throw new Error('Câu quá dài. Hãy dùng một mẫu ngắn trong danh sách.');
    if(!/[.?]$/.test(text))throw new Error('Kết thúc câu bằng dấu chấm (.) hoặc dấu hỏi (?).');
    const mode=text.endsWith('?')?'ask':'tell',body=text.slice(0,-1).trim().replace(/\s+/g,' ');
    const N=`(${nouns.join('|')})`,V=`(${verbs.join('|')})`,P=`(${names.join('|')})`;
    const title=s=>s[0].toUpperCase()+s.slice(1);
    let m,form,rule;
    if((m=body.match(new RegExp(`^every ${N} ${V} some ${N}$`)))){
      const [,n1,v,n2]=m;
      form=forall('$x',implies(atom(title(n1),'$x'),exists('$y',and(atom(title(n2),'$y'),atom(title(v),'$x','$y')))));rule='create_rule1 · ∀x∃y';
    }else if((m=body.match(new RegExp(`^there is some ${N} that every ${N} ${V}$`)))){
      const [,n1,n2,v]=m;
      form=exists('$y',and(atom(title(n1),'$y'),forall('$x',implies(atom(title(n2),'$x'),atom(title(v),'$x','$y')))));rule='create_rule2 · ∃y∀x';
    }else if((m=body.match(new RegExp(`^if a ${N} ${V} a ${N} then the former ${V} the latter$`)))){
      const [,n1,v1,n2,v2]=m;
      form=forall('$x',forall('$y',implies(and(and(atom(title(n1),'$x'),atom(title(n2),'$y')),atom(title(v1),'$x','$y')),atom(title(v2),'$x','$y'))));rule='create_rule3 · former / latter';
    }else if((m=body.match(new RegExp(`^every ${N} is a ${N}$`)))){
      form=forall('$x',implies(atom(title(m[1]),'$x'),atom(title(m[2]),'$x')));rule='Ngữ pháp cơ sở · mọi đối tượng';
    }else if((m=body.match(new RegExp(`^${P} is a ${N}$`)))){
      form=atom(title(m[2]),m[1]);rule='Ngữ pháp cơ sở · sự kiện';
    }else if(mode==='ask'&&(m=body.match(new RegExp(`^is ${P} a ${N}$`)))){
      form=atom(title(m[2]),m[1]);rule='Ngữ pháp cơ sở · câu hỏi';
    }else if((m=body.match(new RegExp(`^${P} ${V} ${P}$`)))){
      form=atom(title(m[2]),m[1],m[3]);rule='Ngữ pháp cơ sở · quan hệ';
    }else if((m=body.match(new RegExp(`^${P} ${V} some ${N}$`)))){
      form=exists('$y',and(atom(title(m[3]),'$y'),atom(title(m[2]),m[1],'$y')));rule='Ngữ pháp cơ sở · tồn tại';
    }else throw new Error('Chưa có quy tắc cho câu này. Dùng các mẫu và từ vựng được hỗ trợ bên dưới.');
    return {mode,ast:form,rule};
  }
  return {evaluate,format,truthTable,liarModels,classify,parse,key};
})();
