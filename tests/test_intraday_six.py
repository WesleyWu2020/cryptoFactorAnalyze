import importlib
import unittest
import numpy as np
import pandas as pd

NAMES = ['repeated_sell_resilience', 'flow_lead_asymmetry', 'unfinished_repair',
         'volume_clock_confirmation', 'market_response_gap', 'price_led_attention']
PREFIX = 'factor_analyse.factor_mining.intraday_'


def context(days=2, symbols=('A','B','C','X'), seed=12):
    rng = np.random.default_rng(seed)
    ix = pd.date_range('2024-01-01', periods=days*288, freq='5min')
    shape = (len(ix), len(symbols))
    r = rng.normal(0, .0006, shape)
    o = 100*np.exp(np.cumsum(r, axis=0)-r)
    c = o*np.exp(r)
    q = rng.uniform(800,1200,shape)
    flow = rng.uniform(-.6,.6,shape)
    fields = {'open':o,'close':c,'high':np.maximum(o,c)*1.002,
              'low':np.minimum(o,c)*.998,'quote_volume':q,
              'volume':q/((o+c)/2),'trade_count':q/10,
              'taker_buy_quote_volume':q*(1+flow)/2}
    out = {k:pd.DataFrame(v,index=ix,columns=symbols) for k,v in fields.items()}
    out['__eligible__'] = pd.DataFrame(True,index=ix,columns=symbols)
    return out


def path(ctx, symbol, r, flow=None, q=None):
    o=100*np.exp(np.cumsum(r)-r); c=o*np.exp(r)
    ctx['open'][symbol]=o; ctx['close'][symbol]=c
    ctx['high'][symbol]=np.maximum(o,c)*1.002
    ctx['low'][symbol]=np.minimum(o,c)*.998
    if q is not None:
        ctx['quote_volume'][symbol]=q; ctx['trade_count'][symbol]=q/10
    ctx['volume'][symbol]=ctx['quote_volume'][symbol]/((o+c)/2)
    if flow is not None:
        ctx['taker_buy_quote_volume'][symbol]=ctx['quote_volume'][symbol]*(1+flow)/2


class SixTests(unittest.TestCase):
    def module(self,name):
        return importlib.import_module(PREFIX+name+'_factor')

    def test_registered_modules_exist(self):
        for name in NAMES:
            with self.subTest(name=name):
                self.assertIsNotNone(importlib.util.find_spec(PREFIX+name+'_factor'))

    def test_semantic_key_matches_registered_ids(self):
        for name in NAMES:
            plan=self.module(name).SEMANTIC_PLAN
            context_id=plan['context']['id'] if plan['context'] else '-'
            qualities='+'.join(sorted(q['id'] for q in plan['qualities'])) or '-'
            expected='|'.join([plan['event']['id'],context_id,qualities,
                               plan['direction']['id'],plan['output']['id']])
            self.assertEqual(plan['semantic_key'],expected,name)

    def test_grid_quality_and_suffix_invariance(self):
        ctx=context(10)
        for name in NAMES:
            m=self.module(name); full=m.measurement_components(ctx)
            self.assertEqual(set(full),{'candidate','control','state'})
            short={k:v.iloc[:8*288].copy() for k,v in ctx.items()}
            for key in full:
                pd.testing.assert_frame_equal(full[key].iloc[:8],m.measurement_components(short)[key])
            self.assertEqual(full['candidate'].shape,(10,4))
            pd.testing.assert_frame_equal(full['candidate'],m.calc_factor(ctx))
            bad={k:v.copy() for k,v in ctx.items()}
            bad['high'].iloc[-1,0]=0
            self.assertTrue(np.isnan(m.calc_factor(bad).iloc[-1,0]))
            missing={k:v.drop(v.index[-2]) for k,v in ctx.items()}
            self.assertTrue(np.isnan(m.calc_factor(missing).iloc[-1,0]))
            const=context(10)
            for s in const['close'].columns:
                path(const,s,np.zeros(2880),np.zeros(2880))
            self.assertTrue(np.isnan(m.calc_factor(const).to_numpy()).all())

    def test_sell_resilience_direction_and_matching(self):
        ctx=context(1,('A','B'))
        flow=np.zeros(288);flow[48:60]=-.6;flow[144:156]=-.6
        a=np.zeros(288);a[48:60]=-.002;a[144:156]=-.0002
        path(ctx,'A',a,flow,np.ones(288)*1000)
        b=np.zeros(288);b[48:60]=-.0002;b[144:156]=-.002
        path(ctx,'B',b,flow,np.ones(288)*1000)
        m=self.module('repeated_sell_resilience')
        self.assertGreater(m.calc_factor(ctx).iloc[0,0],0)
        self.assertLess(m.calc_factor(ctx).iloc[0,1],0)
        flow[144:156]=-.1;path(ctx,'A',a,flow,np.ones(288)*1000)
        self.assertTrue(np.isnan(m.calc_factor(ctx).iloc[0,0]))

    def test_flow_leads_not_reverse(self):
        ctx=context(1,('A','B'))
        rng=np.random.default_rng(9);f=rng.uniform(-.8,.8,288);f[-12:]=.5
        r=np.r_[0,f[:-1]]*.002+rng.normal(0,.00005,288)
        path(ctx,'A',r,f);path(ctx,'B',-r,-f)
        v=self.module('flow_lead_asymmetry').calc_factor(ctx).iloc[0]
        self.assertGreater(v['A'],0);self.assertLess(v['B'],0)

    def test_unfinished_anchor_gap_and_fade(self):
        ctx=context(1,('A','B'))
        r=np.zeros(288);r[72]=-.03;r[73:]=.00003
        f=np.zeros(288);f[72]=-.8;f[73:]=-.05
        q=np.ones(288)*1000;q[72]=5000
        path(ctx,'A',r,f,q);path(ctx,'B',r,np.where(np.arange(288)>72,-.8,f),q)
        v=self.module('unfinished_repair').calc_factor(ctx).iloc[0]
        self.assertGreater(v['A'],v['B']);self.assertGreater(v['A'],0)

    def test_actual_volume_clock_splits_a_large_bar(self):
        helper=importlib.import_module('factor_analyse.factor_mining._intraday_sequence')
        q=np.array([1.,8.,1.]);r=np.array([0.,.08,0.])
        out=helper.volume_segments(q,r,2)
        np.testing.assert_allclose(out['returns'],[.04,.04])
        np.testing.assert_allclose(out['durations'],[1.5,1.5])
        np.testing.assert_allclose(out['quote'],[5.,5.])

    def test_price_first_activity_after_with_fading_pressure(self):
        ctx=context(1,('A','B'))
        r=np.zeros(288);r[80]=.02
        q=np.ones(288)*1000;q[81:93]=5000
        f=np.zeros(288);f[81:93]=.6
        path(ctx,'A',r,f,q)
        f[93:]=.6;path(ctx,'B',r,f,q)
        v=self.module('price_led_attention').calc_factor(ctx).iloc[0]
        self.assertLess(v['A'],0);self.assertLess(v['A'],v['B'])

    def test_volume_clock_signed_confirmation(self):
        ctx=context(1,('A','B'))
        q=np.ones(288)*1000;q[96:144]=8000
        r=np.ones(288)*-.00002;r[96:144]=.0004;r[-24:]=.0001
        path(ctx,'A',r,np.zeros(288),q);path(ctx,'B',-r,np.zeros(288),q)
        v=self.module('volume_clock_confirmation').calc_factor(ctx).iloc[0]
        self.assertGreater(v['A'],0);self.assertLess(v['B'],0)

    def test_prior_beta_catchup_and_flow_condition(self):
        ctx=context(8,('A','B','C','X'))
        rng=np.random.default_rng(81);m=rng.normal(0,.001,2304)
        leader=m.copy();leader[-24:]=.001
        own=.5*m;own[-24:]=.00001
        for symbol,q,r in [('A',1000,own),('B',10000,leader),('C',9000,leader),('X',1e8,m)]:
            path(ctx,symbol,r,np.zeros(2304),np.ones(2304)*q)
        ctx['__eligible__']['X']=False
        module=self.module('market_response_gap');base=module.measurement_components(ctx)
        self.assertGreater(base['candidate'].iloc[-1,0],0)
        self.assertTrue(base['candidate'].iloc[:7].isna().all().all())
        changed={k:v.copy() for k,v in ctx.items()}
        own[-24:]=.002;path(changed,'A',own,np.zeros(2304),np.ones(2304)*1000)
        after=module.measurement_components(changed)
        self.assertLess(after['candidate'].iloc[-1,0],0)
        self.assertAlmostEqual(after['control'].iloc[-1,0]-base['control'].iloc[-1,0],-24*(.002-.00001),places=11)
        # No own inclusion in shock, and today's own returns never refit beta.
        own[-24:]=.00001;f=np.zeros(2304);f[-24:]=-.6
        path(changed,'A',own,f,np.ones(2304)*1000)
        self.assertEqual(module.calc_factor(changed).iloc[-1,0],0)

    def test_raw_quality_failures_and_missing_calendar_day(self):
        ctx=context(10)
        variants=[]
        for field,value in [('taker_buy_quote_volume',1e9),('volume',1e-10),('open',np.nan),('trade_count',0)]:
            bad={k:v.copy() for k,v in ctx.items()};bad[field].iloc[-1,0]=value;variants.append(bad)
        missing={k:v.drop(v.index[4*288:5*288]) for k,v in ctx.items()}
        for name in NAMES:
            m=self.module(name)
            for bad in variants:self.assertTrue(np.isnan(m.calc_factor(bad).iloc[-1,0]),name)
            out=m.calc_factor(missing)
            self.assertEqual(len(out),10);self.assertTrue(out.iloc[4].isna().all())

    def test_close_to_close_path_captures_between_bar_jump(self):
        from factor_analyse.factor_mining._intraday_sequence import panels
        ctx=context(1,('A',));r=np.zeros(288)
        path(ctx,'A',r,np.zeros(288),np.ones(288)*1000)
        for field in ['open','close','high','low']:
            ctx[field].iloc[100:,0]*=1.02
        ctx['volume']['A']=ctx['quote_volume']['A']/ctx['close']['A']
        p=self.module('flow_lead_asymmetry').SETTING['params']
        _,a,good,_=next(panels(ctx,p))
        self.assertTrue(good[0]);self.assertAlmostEqual(a['r'][100,0],np.log(1.02))
        self.assertAlmostEqual(a['r'][:,0].sum(),np.log(1.02))

    def test_early_volume_move_retained_with_flat_late_prices(self):
        ctx=context(1,('A',))
        q=np.ones(288)*1000;q[48:96]=8000
        r=np.zeros(288);r[48:96]=.0004
        path(ctx,'A',r,np.zeros(288),q)
        out=self.module('volume_clock_confirmation').measurement_components(ctx)
        self.assertGreater(out['candidate'].iloc[0,0],0)
        self.assertAlmostEqual(out['state'].iloc[0,0],1)

    def test_price_attention_rejects_contemporaneous_activity_burst(self):
        ctx=context(1,('A',))
        r=np.zeros(288);r[80]=.02
        q=np.ones(288)*1000;q[80:93]=5000
        f=np.zeros(288);f[81:93]=.6
        path(ctx,'A',r,f,q)
        module=self.module('price_led_attention')
        self.assertTrue(np.isnan(module.calc_factor(ctx).iloc[0,0]))
        q[80]=1000;path(ctx,'A',r,f,q)
        self.assertLess(module.calc_factor(ctx).iloc[0,0],0)

    def test_nonmembers_cannot_change_market_response(self):
        ctx=context(9);ctx['__eligible__']['X']=False
        m=self.module('market_response_gap');base=m.calc_factor(ctx)
        changed={k:v.copy() for k,v in ctx.items()}
        r=np.tile(np.sin(np.arange(288))*.03,9)
        path(changed,'X',r,np.ones(2592)*.9,np.ones(2592)*1e9)
        pd.testing.assert_frame_equal(base[['A','B','C']],m.calc_factor(changed)[['A','B','C']])


if __name__=='__main__': unittest.main()
