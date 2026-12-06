import test from "node:test";
import assert from "node:assert/strict";
import {activeLegs, format, materializePlan, mixMatrices, number, positions, rowsToCsv} from "../src/data.ts";

test("treats missing numeric data as unavailable and keeps explicit zero", () => {
  assert.equal(number(null),null);
  assert.equal(number("0"),0);
  assert.equal(number(Infinity),null);
  assert.equal(format(null),"—");
});
test("mixes independent pheromone matrices using the selected action", () => {
  assert.deepEqual(mixMatrices([[1,3]],[[3,1]],.25,"combined"),[[2.5,1.5]]);
  assert.deepEqual(mixMatrices([[1,3]],[[3,1]],.25,"difference"),[[-2,2]]);
});
test("renders only executed legs visible at the specified epoch", () => {
  const legs=[{path_lonlat:[[65,12],[66,13]],vessel:0,epoch:0},{path_lonlat:[[66,13],[67,14]],vessel:0,epoch:2}];
  const visible=activeLegs(legs,1);
  assert.deepEqual(positions(visible,[{start:"r00c00"}],[{cell_id:"r00c00",latitude:12,longitude:65}]),[{index:0,coord:[66,13]}]);
  assert.equal(materializePlan({path_lonlat:[[[65,12],[66,13]],[[70,10]]]},1).length,1);
});
test("exports empty fields, commas, and quoted strings safely", () => {
  assert.equal(rowsToCsv([{x:'a,"b"',y:null},{x:"z",q:4}]),'"x","y","q"\n"a,""b""","",""\n"z","","4"');
});

