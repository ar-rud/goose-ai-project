### At firsst 
Put preprocessing script and all notebooks for train and inference in same directory as original dataset(downloaded from internet and not processed by you)

```
python prepare_goose.py --long-side 1280 --keep 1.0 --void-ignore --zip
```

keep   -   coeficient of part of original dataset included (0.5 is about a half of all images)
