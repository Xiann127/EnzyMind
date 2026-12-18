import unittest
import pandas as pd
from .merge import merge


class MergeTest(unittest.TestCase):
    def setUp(self):
        self.base=pd.DataFrame(dict(dataset_id=['A01']*2,subtask=['test']*2,sample_id=['x','y'],
            sequence_hash=['a','b'],label_binary=[0,1],label_continuous=[0,1],group=[0,0],
            DEKP=[1.,None],DEKP_source=['frozen','missing']))
        self.batch=self.base.copy()
        self.batch.loc[1,['DEKP','DEKP_source']]=[2.,'new']

    def test_fill_and_replay(self):
        result=merge(self.base,self.batch.iloc[::-1])
        self.assertEqual(result.DEKP.tolist(),[1.,2.])
        self.assertEqual(result.DEKP_source.tolist(),['frozen','new'])
        pd.testing.assert_frame_equal(result,merge(result,self.batch))

    def test_conflicts(self):
        for field,value in [('label_binary',1),('DEKP',3.),('sequence_hash','wrong'),('sample_id','new')]:
            batch=self.batch.copy()
            batch.loc[0,field]=value
            with self.assertRaises((ValueError,AssertionError)):
                merge(self.base,batch)
        with self.assertRaises(ValueError):
            merge(self.base,pd.concat([self.batch,self.batch]))
