/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

import { describe, it, expect } from 'vitest';
import { RelationshipType } from '@ifc-lite/data';
import { IfcParser } from './ifc-parser.js';
import { attachDataStoreAccessors, type IfcStoreData } from './data-store-accessors.js';

// Wall #10 has two psets (#21 before #51 in byType, linked #51 before #21 in relationships); Wall #11 has one pset + one qset.
const SAMPLE_IFC = [
  'ISO-10303-21;', 'HEADER;',
  "FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');",
  "FILE_NAME('sample.ifc','2026-01-01T00:00:00',(''),(''),'','','');",
  "FILE_SCHEMA(('IFC4'));", 'ENDSEC;', 'DATA;',
  "#1=IFCPROJECT('0000000000000000000001',$,'Proj',$,$,$,$,$,$);",
  "#10=IFCWALL('0000000000000000000010',$,'Wall-1',$,$,$,$,$,$);",
  "#11=IFCWALL('0000000000000000000011',$,'Wall-2',$,$,$,$,$,$);",
  "#20=IFCPROPERTYSINGLEVALUE('FireRating',$,IFCLABEL('REI60'),$);",
  "#21=IFCPROPERTYSET('0000000000000000000021',$,'Pset_WallCommon',$,(#20));",
  "#50=IFCPROPERTYSINGLEVALUE('Acoustic',$,IFCLABEL('45dB'),$);",
  "#51=IFCPROPERTYSET('0000000000000000000051',$,'Pset_WallExtra',$,(#50));",
  "#52=IFCRELDEFINESBYPROPERTIES('0000000000000000000052',$,$,$,(#10),#51);",
  "#22=IFCRELDEFINESBYPROPERTIES('0000000000000000000022',$,$,$,(#10,#11),#21);",
  "#30=IFCQUANTITYLENGTH('Length',$,$,4.5,$);",
  "#31=IFCELEMENTQUANTITY('0000000000000000000031',$,'Qto_WallBaseQuantities',$,$,(#30));",
  "#32=IFCRELDEFINESBYPROPERTIES('0000000000000000000032',$,$,$,(#10,#11),#31);",
  'ENDSEC;', 'END-ISO-10303-21;',
].join('\n');

function defineLazy(target: IfcStoreData, propMap: Map<number, number[]>, qtoMap: Map<number, number[]>, counts: { p: number; q: number }): void {
  Object.defineProperty(target, 'onDemandPropertyMap', {
    configurable: true, enumerable: true,
    get() { counts.p++; Object.defineProperty(target, 'onDemandPropertyMap', { value: propMap, configurable: true, enumerable: true }); return propMap; },
  });
  Object.defineProperty(target, 'onDemandQuantityMap', {
    configurable: true, enumerable: true,
    get() { counts.q++; Object.defineProperty(target, 'onDemandQuantityMap', { value: qtoMap, configurable: true, enumerable: true }); return qtoMap; },
  });
}

describe('attachDataStoreAccessors O(degree) lazy on-demand lookup', () => {
  it('matches fresh and byType-rebuilt maps without materializing, and falls back cleanly', async () => {
    const fresh = await new IfcParser().parseColumnar(new TextEncoder().encode(SAMPLE_IFC).buffer);
    const { getEntity: _ge, getEntitiesByType: _get, getProperties: _gp, getQuantities: _gq, onDemandPropertyMap: _op, onDemandQuantityMap: _oq, ...rest } = fresh;

    // 1. Single-set parity directly against the real parser-built onDemandPropertyMap / onDemandQuantityMap
    const freshCounts = { p: 0, q: 0 };
    const freshLazyData: IfcStoreData = { ...rest };
    defineLazy(freshLazyData, fresh.onDemandPropertyMap!, fresh.onDemandQuantityMap!, freshCounts);
    const freshLazy = attachDataStoreAccessors(freshLazyData, { directLazyLookup: true });
    expect(freshLazy.getProperties(11)).toEqual(fresh.getProperties(11));
    expect(freshLazy.getQuantities(11)).toEqual(fresh.getQuantities(11));
    expect(freshLazy.getProperties(999)).toEqual([]);
    expect(freshLazy.getQuantities(999)).toEqual([]);
    expect(freshCounts).toEqual({ p: 0, q: 0 });

    // 2. Multi-set parity against byType traversal (the algorithm rebuildOnDemandMaps runs on cache/OPFS restore)
    expect(fresh.relationships.inverse.getTargets(10, RelationshipType.DefinesByProperties).filter((id) => id === 21 || id === 51)).toEqual([51, 21]);
    const rebuiltProps = new Map<number, number[]>();
    for (const psetId of fresh.entityIndex.byType.get('IFCPROPERTYSET') ?? []) {
      for (const eid of fresh.relationships.getRelated(psetId, RelationshipType.DefinesByProperties, 'forward')) {
        const list = rebuiltProps.get(eid) ?? []; list.push(psetId); rebuiltProps.set(eid, list);
      }
    }
    const orderCounts = { p: 0, q: 0 };
    const orderData: IfcStoreData = { ...rest };
    defineLazy(orderData, rebuiltProps, fresh.onDemandQuantityMap!, orderCounts);
    const orderStore = attachDataStoreAccessors(orderData, { directLazyLookup: true });
    const directProps = orderStore.getProperties(10);
    expect(directProps.map((p) => p.name)).toEqual(['Pset_WallCommon', 'Pset_WallExtra']);
    expect(orderCounts).toEqual({ p: 0, q: 0 });
    void orderStore.onDemandPropertyMap;
    expect(orderStore.getProperties(10)).toEqual(directProps);

    // 3. Default behavior materializes lazy maps; missing relationships.inverse falls back to lazy maps
    const defaultCounts = { p: 0, q: 0 };
    const defaultData: IfcStoreData = { ...rest };
    defineLazy(defaultData, fresh.onDemandPropertyMap!, fresh.onDemandQuantityMap!, defaultCounts);
    expect(attachDataStoreAccessors(defaultData).getProperties(11)).toEqual(fresh.getProperties(11));
    expect(defaultCounts.p).toBeGreaterThan(0);

    const noInvCounts = { p: 0, q: 0 };
    const noInverseData: IfcStoreData = { ...rest };
    Reflect.set(noInverseData, 'relationships', undefined);
    defineLazy(noInverseData, fresh.onDemandPropertyMap!, fresh.onDemandQuantityMap!, noInvCounts);
    const noInv = attachDataStoreAccessors(noInverseData, { directLazyLookup: true });
    expect(noInv.getProperties(11)).toEqual(fresh.getProperties(11));
    expect(noInv.getQuantities(11)).toEqual(fresh.getQuantities(11));
    expect(noInvCounts.p).toBeGreaterThan(0);
    expect(noInvCounts.q).toBeGreaterThan(0);
  });
});
